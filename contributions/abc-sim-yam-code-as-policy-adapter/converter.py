"""ABC-Sim Dual-YAM Code-as-Policy Rollouts | ShareRUA Custom + Adapter | Apache-2.0

Original dataset: Binh Pham (https://huggingface.co/datasets/binhpham/abc-code-as-policy, Apache-2.0),
built on ABC-Sim (amazon-far/abc, Apache-2.0) and MuJoCo (Apache-2.0).
ShareRUA adapter and physical contract alignment: Junhao Chen (SIGS, Tsinghua University).

Converts the native closed-loop Code-as-Policy trajectories from the `selfwin` split
(8,340 verified successful episodes across 38 Parquet shards, 5 manipulation families,
and 5 curriculum rungs) into ShareRUA Unified Superset Chat-JSON (`rollouts.jsonl` + `frames/`),
mapping each assistant turn's decision-time visual-spatial plan to `reasoning_content`,
its executable Python cell to a structured `python` tool call, and each simulator cell receipt
with returned camera frames (`top`, `left_wrist`, `right_wrist`) to a paired `role: "tool"` message.

Dependencies (Python 3.10+):
    pip install pyarrow Pillow huggingface_hub

Usage:
    # Fast 5-episode sample spanning all 5 task families (reads only Row Group 0 via HTTP range requests):
    python3 converter.py --out workspace/abc-sim-yam-code-as-policy-adapter/staging --limit 5

    # Full 8,340-episode conversion across all 38 pinned selfwin Parquet shards:
    python3 converter.py --out /path/to/full_out --all

    # Offline conversion from a local Hugging Face snapshot of binhpham/abc-code-as-policy:
    python3 converter.py --out /path/to/out --source-dir /path/to/local_repo --offline --all

Security note: Never execute recorded Python cells from the dataset.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
from typing import Any

from PIL import Image
import pyarrow.parquet as pq

HF_DATASET_ID = "binhpham/abc-code-as-policy"
PINNED_REVISION = "f89b5675fbc65cc7097fd1b821c5b9dfd209d69c"
SELFWIN_SHARD_COUNT = 38
DEFAULT_MAX_PER_LAYOUT = 10

PYTHON_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
HOST_PATH_SANITIZE_RE = re.compile(
    r"(?:/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|/root/[A-Za-z0-9._-]+/)"
)

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": (
                "Execute one Python cell in the persistent MuJoCo ABC-Sim dual-YAM robot interpreter "
                "(preloaded with `np`, `math`, `robot`, `Pose`, `top_down`, `show`, `done`)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python source code cell to execute in the episode interpreter.",
                    }
                },
                "required": ["code"],
            },
        },
    }
]


def _sanitize_text(text: str) -> str:
    """Remove any accidental host-local path prefixes while preserving content verbatim."""
    return HOST_PATH_SANITIZE_RE.sub("./", text)


def _extract_image_bytes(img_obj: Any) -> bytes:
    """Extract raw image bytes from a PyArrow struct {bytes, path} or PIL Image."""
    if isinstance(img_obj, dict) and img_obj.get("bytes") is not None:
        return bytes(img_obj["bytes"])
    if isinstance(img_obj, (bytes, bytearray)):
        return bytes(img_obj)
    if isinstance(img_obj, Image.Image):
        buf = io.BytesIO()
        img_obj.save(buf, format="JPEG", quality=90)
        return buf.getvalue()
    raise ValueError(f"Unsupported image payload type: {type(img_obj)!r}")


def _save_frame(raw_bytes: bytes, out_dir: Path, ep_uid: str, img_idx: int, jpeg_quality: int = 90) -> str:
    """Decode, verify, and save an RGB camera frame as JPEG under frames/<ep_uid>/."""
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im.load()
        rgb = im.convert("RGB")
        rel_path = f"frames/{ep_uid}/img_{img_idx:03d}.jpg"
        dest = out_dir / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(dest, format="JPEG", quality=jpeg_quality, optimize=True)
    return rel_path


def _split_plan_and_code(text: str) -> tuple[str, str]:
    """Split an assistant turn into (visual-spatial plan, Python code cell)."""
    match = PYTHON_BLOCK_RE.search(text)
    if not match:
        raise ValueError("Assistant turn missing fenced ```python``` code block")
    plan = text[: match.start()].strip()
    code = match.group(1).strip()
    trailing = text[match.end() :].strip()
    if trailing:
        plan = f"{plan}\n\n{trailing}".strip() if plan else trailing
    if not code:
        raise ValueError("Assistant turn has empty Python code cell")
    return _sanitize_text(plan), _sanitize_text(code)


def _parse_arm_state_line(text: str) -> dict[str, Any]:
    """Extract structured EEF pose and gripper telemetry from the native `# Robot state` block."""
    state: dict[str, Any] = {}
    for arm in ("left", "right"):
        m = re.search(
            rf"-\s*{arm} arm:\s*tool position\s*\[([^\]]+)\]\s*m,\s*quat\s*\(w,x,y,z\)\s*\[([^\]]+)\],\s*gripper opening\s*([0-9.]+)",
            text,
        )
        if m:
            pos = [round(float(v.strip()), 4) for v in m.group(1).split(",")]
            quat = [round(float(v.strip()), 4) for v in m.group(2).split(",")]
            grip = round(float(m.group(3)), 4)
            state[f"{arm}_arm_eef_pos_m"] = pos
            state[f"{arm}_arm_eef_quat_wxyz"] = quat
            state[f"{arm}_gripper_open"] = [grip]
    return state


def convert_episode_row(row: dict[str, Any], out_dir: Path, jpeg_quality: int = 90) -> dict[str, Any]:
    """Convert one `binhpham/abc-code-as-policy` selfwin Parquet row into a ShareRUA rollout dict."""
    raw_id = str(row["id"]).strip()
    ep_uid = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_id)
    task = str(row.get("task") or "unknown_task").strip()
    family = str(row.get("family") or "unknown_family").strip()
    rung = str(row.get("rung") or "unknown_rung").strip()
    seed = row.get("seed")
    layout_id = f"{task}__seed_{seed}" if seed is not None else ep_uid

    raw_messages = row["messages"]
    raw_images = row["images"]
    img_cursor = 0

    converted_messages: list[dict[str, Any]] = []
    supervise_indices: list[int] = []
    call_counter = 0
    last_tool_call_id: str | None = None

    for msg_idx, msg in enumerate(raw_messages):
        role = str(msg.get("role") or "").strip()
        blocks = msg.get("content") or []

        if role == "system":
            sys_text = "\n".join(
                _sanitize_text(str(b.get("text") or ""))
                for b in blocks
                if isinstance(b, dict) and b.get("type") == "text"
            ).strip()
            converted_messages.append({"role": "system", "content": sys_text})
            continue

        if role == "assistant":
            asst_text = "\n".join(
                str(b.get("text") or "")
                for b in blocks
                if isinstance(b, dict) and b.get("type") == "text"
            ).strip()
            plan, code = _split_plan_and_code(asst_text)
            call_counter += 1
            tc_id = f"call_{call_counter:02d}"
            last_tool_call_id = tc_id

            asst_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": "python",
                            "arguments": json.dumps({"code": code}, ensure_ascii=False),
                        },
                    }
                ],
            }
            if plan:
                asst_msg["reasoning_content"] = plan
            supervise_indices.append(len(converted_messages))
            converted_messages.append(asst_msg)
            continue

        if role == "user":
            content_blocks: list[dict[str, Any]] = []
            joined_text_parts: list[str] = []
            for blk in blocks:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "text":
                    txt = _sanitize_text(str(blk.get("text") or ""))
                    if txt:
                        content_blocks.append({"type": "text", "text": txt})
                        joined_text_parts.append(txt)
                elif btype == "image":
                    if img_cursor >= len(raw_images):
                        raise ValueError(
                            f"{raw_id}: image placeholder index {img_cursor} exceeds len(images)={len(raw_images)}"
                        )
                    raw_img_bytes = _extract_image_bytes(raw_images[img_cursor])
                    rel_img = _save_frame(raw_img_bytes, out_dir, ep_uid, img_cursor, jpeg_quality=jpeg_quality)
                    content_blocks.append({"type": "image", "image": rel_img})
                    img_cursor += 1

            # Append canonical JSON telemetry parsed verbatim from `# Robot state` so downstream loaders
            # can read structured EEF pose fields directly alongside the original simulator receipt.
            parsed_state = _parse_arm_state_line("\n".join(joined_text_parts))
            if parsed_state:
                content_blocks.append(
                    {
                        "type": "text",
                        "text": "State: " + json.dumps(parsed_state, ensure_ascii=False),
                    }
                )

            if last_tool_call_id is None:
                # Initial reset observation (before the first Python cell runs)
                converted_messages.append({"role": "user", "content": content_blocks})
            else:
                # Execution receipt + returned camera views for the immediately preceding `python` cell
                converted_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": last_tool_call_id,
                        "name": "python",
                        "content": content_blocks,
                    }
                )
            continue

        raise ValueError(f"{raw_id}: unexpected message role {role!r} at index {msg_idx}")

    if img_cursor != len(raw_images):
        raise ValueError(f"{raw_id}: consumed {img_cursor} images, expected {len(raw_images)}")

    return {
        "uid": ep_uid,
        "tools": TOOLS_SCHEMA,
        "messages": converted_messages,
        "supervise": supervise_indices,
        "meta": {
            "episode_id": str(row.get("episode") or raw_id),
            "source_episode_ref": raw_id,
            "source_revision": PINNED_REVISION,
            "benchmark": "custom_abc_sim_yam",
            "suite_or_task": f"{family}/{task}",
            "task_family": family,
            "curriculum_rung": rung,
            "layout_id": layout_id,
            "seed": int(seed) if seed is not None else None,
            "sdk_profile": str(row.get("sdk_profile") or "minimal_v2_unaided"),
            "perturbation": str(row.get("perturbation") or ""),
            "origin": str(row.get("origin") or "selfwin"),
            "split": "train",
            "success": True,
            "success_evidence": (
                "Upstream selfwin filter: verified simulator task completion on done() call "
                "within median successful subtask turn budget."
            ),
        },
    }


def _open_parquet(shard_rel: str, source_dir: Path | None, offline: bool):
    if source_dir is not None:
        local_path = source_dir / shard_rel
        if not local_path.is_file():
            raise FileNotFoundError(f"Missing local shard: {local_path}")
        return local_path.open("rb")
    if offline:
        raise FileNotFoundError(f"--offline specified without --source-dir for {shard_rel}")
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    remote_path = f"datasets/{HF_DATASET_ID}@{PINNED_REVISION}/{shard_rel}"
    return fs.open(remote_path, "rb")


def _select_diverse_sample_indices(pf: pq.ParquetFile, limit: int) -> list[tuple[int, int]]:
    """Select up to `limit` episodes maximizing coverage across all 5 manipulation families."""
    meta_cols = ["id", "family", "rung", "n_assistant", "n_images"]
    picks: list[tuple[int, int]] = []
    seen_families: set[str] = set()
    fallback: list[tuple[int, int]] = []

    for rg in range(pf.num_row_groups):
        d = pf.read_row_group(rg, columns=meta_cols).to_pydict()
        for i in range(len(d["id"])):
            fam = str(d["family"][i])
            na = int(d["n_assistant"][i] or 0)
            ni = int(d["n_images"][i] or 0)
            if fam not in seen_families and na >= 4 and ni >= 5:
                seen_families.add(fam)
                picks.append((rg, i))
            else:
                fallback.append((rg, i))
            if len(picks) >= limit:
                return picks[:limit]
        if len(seen_families) >= 5 and len(picks) + len(fallback) >= limit:
            break

    for item in fallback:
        if len(picks) >= limit:
            break
        if item not in picks:
            picks.append(item)
    return picks[:limit]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Output directory for rollouts.jsonl + frames/")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Optional local snapshot directory of binhpham/abc-code-as-policy",
    )
    parser.add_argument("--offline", action="store_true", help="Disable all network requests (requires --source-dir)")
    parser.add_argument("--jpeg-quality", type=int, default=90, help="JPEG quality for extracted RGB frames")
    parser.add_argument(
        "--max-per-layout",
        type=int,
        default=DEFAULT_MAX_PER_LAYOUT,
        help="Per-layout episode cap (default: 10)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--limit", type=int, default=5, help="Number of diverse episodes to convert (default: 5)")
    mode.add_argument("--all", action="store_true", help="Convert all 8,340 episodes across all 38 selfwin shards")
    args = parser.parse_args(argv)

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Copy sibling contract.json and submission.json if invoked from contributions/<slug>/
    here = Path(__file__).resolve().parent
    for meta_name in ("contract.json", "submission.json"):
        src_meta = here / meta_name
        dst_meta = out_dir / meta_name
        if src_meta.is_file() and src_meta.resolve() != dst_meta.resolve():
            shutil.copyfile(src_meta, dst_meta)

    read_cols = [
        "id",
        "episode",
        "task",
        "family",
        "rung",
        "seed",
        "perturbation",
        "sdk_profile",
        "origin",
        "messages",
        "images",
    ]
    layout_counts: Counter[str] = Counter()
    converted = 0
    total_turns = 0
    total_images = 0
    families_seen: Counter[str] = Counter()

    rollouts_tmp = out_dir / "rollouts.jsonl.partial"
    with rollouts_tmp.open("w", encoding="utf-8") as dest:
        if args.all:
            shard_names = [f"selfwin/train-{i:05d}-of-{SELFWIN_SHARD_COUNT:05d}.parquet" for i in range(SELFWIN_SHARD_COUNT)]
            for shard_rel in shard_names:
                with _open_parquet(shard_rel, args.source_dir, args.offline) as f:
                    pf = pq.ParquetFile(f)
                    for rg in range(pf.num_row_groups):
                        tbl = pf.read_row_group(rg, columns=read_cols)
                        cols = tbl.to_pydict()
                        n = len(cols["id"])
                        for i in range(n):
                            row = {k: cols[k][i] for k in read_cols}
                            lkey = f"{row['task']}__seed_{row['seed']}"
                            if args.max_per_layout > 0 and layout_counts[lkey] >= args.max_per_layout:
                                continue
                            ep = convert_episode_row(row, out_dir, jpeg_quality=args.jpeg_quality)
                            layout_counts[lkey] += 1
                            dest.write(json.dumps(ep, ensure_ascii=False) + "\n")
                            converted += 1
                            total_turns += len(ep["supervise"])
                            total_images += len(row["images"])
                            families_seen[str(row["family"])] += 1
        else:
            shard_rel = f"selfwin/train-00000-of-{SELFWIN_SHARD_COUNT:05d}.parquet"
            with _open_parquet(shard_rel, args.source_dir, args.offline) as f:
                pf = pq.ParquetFile(f)
                picks = _select_diverse_sample_indices(pf, args.limit)
                by_rg: dict[int, list[int]] = {}
                for rg, idx in picks:
                    by_rg.setdefault(rg, []).append(idx)
                for rg, indices in sorted(by_rg.items()):
                    tbl = pf.read_row_group(rg, columns=read_cols)
                    cols = tbl.to_pydict()
                    for idx in indices:
                        row = {k: cols[k][idx] for k in read_cols}
                        lkey = f"{row['task']}__seed_{row['seed']}"
                        if args.max_per_layout > 0 and layout_counts[lkey] >= args.max_per_layout:
                            continue
                        ep = convert_episode_row(row, out_dir, jpeg_quality=args.jpeg_quality)
                        layout_counts[lkey] += 1
                        dest.write(json.dumps(ep, ensure_ascii=False) + "\n")
                        converted += 1
                        total_turns += len(ep["supervise"])
                        total_images += len(row["images"])
                        families_seen[str(row["family"])] += 1

    rollouts_path = out_dir / "rollouts.jsonl"
    rollouts_tmp.replace(rollouts_path)
    sha256 = hashlib.sha256(rollouts_path.read_bytes()).hexdigest()
    print(
        json.dumps(
            {
                "status": "OK",
                "hf_dataset_id": HF_DATASET_ID,
                "hf_revision": PINNED_REVISION,
                "episodes": converted,
                "supervised_turns": total_turns,
                "images": total_images,
                "families": dict(families_seen),
                "rollouts_jsonl_sha256": sha256,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
