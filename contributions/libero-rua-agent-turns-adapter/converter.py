"""LIBERO RUA Agent Turns v1 | ShareRUA Custom + Adapter | MIT

Original dataset: Demomasterlqx/libero_rua_data_v1 (MIT license)
    https://huggingface.co/datasets/Demomasterlqx/libero_rua_data_v1
ShareRUA adapter and physical contract alignment: Junhao Chen (SIGS, Tsinghua University).

Reconstructs full multi-turn closed-loop RUA trajectories from the prefix-expanded
ms-swift JSONL (`success.jsonl`) in `Demomasterlqx/libero_rua_data_v1` (375 verified
successful episodes across libero_spatial, libero_object, libero_goal, and libero_10).

Why reconstruction matters:
    In upstream `success.jsonl`, each row is one prefix up to turn `t`, where earlier
    assistant turns have `"loss": false` and omit their `<think>` blocks, while the
    final assistant message of row `t` preserves the full `<think>...</think>` visual-
    spatial reasoning + fenced JSON delta action for turn `t`. Grouping rows by
    `meta.episode` in `meta.turn` order restores the complete multi-turn rollout with
    every turn's native `<think>` rationale intact.

Holdout separation (`split_by_episode_meta`):
    - `meta.split = "train"`: `libero_spatial`, `libero_object`, `libero_goal` with `trial_id >= 5`
    - `meta.split = "eval"`: all `libero_10` episodes + all `trial_id < 5` official eval states

Dependencies (Python 3.10+):
    pip install Pillow huggingface_hub

Usage:
    # Fast 4-episode sample spanning all 4 LIBERO suites (3 train + 1 eval):
    python3 converter.py --out workspace/libero-rua-agent-turns-adapter/staging --limit 4

    # Full 375-episode conversion from pinned HF revision:
    python3 converter.py --out /path/to/full_out --all

    # Offline conversion from a local snapshot of Demomasterlqx/libero_rua_data_v1:
    python3 converter.py --out /path/to/out --source-dir /path/to/local_repo --offline --all
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import shutil
from typing import Any
import urllib.request

from PIL import Image

HF_DATASET_ID = "Demomasterlqx/libero_rua_data_v1"
PINNED_REVISION = "8792f75c96fcf0ebb0c2260346c906a623ebcee3"
DEFAULT_JSONL_FILE = "success.jsonl"
DEFAULT_MAX_PER_LAYOUT = 10

HOST_PATH_SANITIZE_RE = re.compile(
    r"(?:/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|/root/[A-Za-z0-9._-]+/)"
)
TASK_HEADER_RE = re.compile(r"##\s*TASK\s*\n+(.+?)(?:\n\s*##|\Z)", re.DOTALL)
IMAGE_PLACEHOLDER_SPLIT_RE = re.compile(r"\[agentview\]<image>\[wrist\]<image>")

# Four compact verified successful episodes spanning all 4 LIBERO suites (3 train + 1 eval)
DEFAULT_SAMPLE_EPISODES = (
    "attempts/libero_goal/0/10/0001/episode",
    "attempts/libero_object/7/12/0001/episode",
    "attempts/libero_spatial/0/9/0001/episode",
    "attempts/libero_10/5/1/0002/episode",
)


def _sanitize_text(text: str) -> str:
    """Remove accidental host-local path prefixes while preserving content verbatim."""
    return HOST_PATH_SANITIZE_RE.sub("./", text)


def _extract_task_instruction(system_content: str) -> str:
    """Extract the natural-language LIBERO task instruction from the system prompt."""
    match = TASK_HEADER_RE.search(system_content)
    if match:
        return " ".join(match.group(1).strip().split())
    return ""


def _resolve_split(suite: str, trial_id: int) -> str:
    """Apply ShareRUA LIBERO holdout rules: libero_10 and trial_id 0..4 are eval."""
    if suite == "libero_10" or trial_id < 5:
        return "eval"
    return "train"


def _fetch_hf_file(
    rel_path: str,
    *,
    revision: str,
    source_dir: Path | None,
    offline: bool,
    cache_dir: Path | None = None,
) -> Path:
    """Return a local Path to `rel_path` from `source_dir` or Hugging Face Hub."""
    if source_dir is not None:
        local = source_dir / rel_path
        if not local.exists():
            raise FileNotFoundError(f"Missing local upstream file: {local}")
        return local
    if offline:
        raise ValueError("--offline requires --source-dir pointing to a local snapshot")

    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=HF_DATASET_ID,
            repo_type="dataset",
            filename=rel_path,
            revision=revision,
            cache_dir=str(cache_dir) if cache_dir else None,
        )
        return Path(downloaded)
    except ImportError:
        dest = (cache_dir or Path("/tmp/libero_rua_cache")) / revision / rel_path
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/{HF_DATASET_ID}/resolve/{revision}/{rel_path}"
            req = urllib.request.Request(url, headers={"User-Agent": "sharerua-adapter/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as fh:
                shutil.copyfileobj(resp, fh)
        return dest


def _copy_and_verify_frame(
    src_path: Path,
    out_dir: Path,
    ep_uid: str,
    turn_idx: int,
    cam_id: str,
) -> str:
    """Verify an upstream JPEG frame decodes cleanly and copy it into frames/<ep_uid>/."""
    with Image.open(src_path) as im:
        im.verify()
    rel_path = f"frames/{ep_uid}/t{turn_idx:03d}_{cam_id}.jpg"
    dest = out_dir / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    dest.write_bytes(src_path.read_bytes())
    return rel_path


def _parse_env_args(meta: dict[str, Any]) -> dict[str, Any]:
    raw = meta.get("env_args")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        return json.loads(raw)
    return {}


def _convert_episode(
    ep_key: str,
    rows: list[dict[str, Any]],
    *,
    out_dir: Path,
    revision: str,
    source_dir: Path | None,
    offline: bool,
    cache_dir: Path | None,
) -> dict[str, Any]:
    """Reconstruct one complete multi-turn ShareRUA episode from its prefix rows."""
    # Sort prefix rows by number of messages (and turn index) so prefix[t] ends at turn t
    ordered = sorted(
        rows,
        key=lambda r: (len(r.get("messages") or []), int((r.get("meta") or {}).get("turn", 0))),
    )
    final_row = ordered[-1]
    meta = dict(final_row.get("meta") or {})
    env_args = _parse_env_args(meta)
    suite = str(env_args.get("suite") or "unknown")
    task_id = int(env_args.get("task_id", -1))
    trial_id = int(env_args.get("trial_id", -1))
    ep_split = _resolve_split(suite, trial_id)

    # Index native assistant replies (with <think> blocks) by their position in messages[]
    native_asst_by_msg_idx: dict[int, str] = {}
    for row in ordered:
        msgs = row.get("messages") or []
        if msgs and msgs[-1].get("role") == "assistant":
            native_asst_by_msg_idx[len(msgs) - 1] = str(msgs[-1].get("content") or "")

    final_msgs = final_row.get("messages") or []
    final_images = list(final_row.get("images") or [])
    if not final_msgs or final_msgs[0].get("role") != "system":
        raise ValueError(f"Episode {ep_key}: expected leading system message")

    ep_uid = f"{suite}-task{task_id:02d}-trial{trial_id:02d}"
    layout_id = f"{suite}/task_{task_id:02d}/trial_{trial_id:02d}"
    system_content = _sanitize_text(str(final_msgs[0].get("content") or "").strip())
    instruction = _extract_task_instruction(system_content)

    out_messages: list[dict[str, Any]] = [{"role": "system", "content": system_content}]
    supervise_indices: list[int] = []
    img_cursor = 0
    turn_idx = 0

    for msg_idx, msg in enumerate(final_msgs[1:], start=1):
        role = msg.get("role")
        raw_content = _sanitize_text(str(msg.get("content") or ""))

        if role == "user":
            n_placeholders = raw_content.count("<image>")
            if n_placeholders != 2:
                raise ValueError(
                    f"Episode {ep_key} msg {msg_idx}: expected 2 camera placeholders, found {n_placeholders}"
                )
            if img_cursor + 2 > len(final_images):
                raise ValueError(f"Episode {ep_key} msg {msg_idx}: image list exhausted")
            agentview_rel = final_images[img_cursor]
            wrist_rel = final_images[img_cursor + 1]
            img_cursor += 2

            agentview_src = _fetch_hf_file(
                agentview_rel,
                revision=revision,
                source_dir=source_dir,
                offline=offline,
                cache_dir=cache_dir,
            )
            wrist_src = _fetch_hf_file(
                wrist_rel,
                revision=revision,
                source_dir=source_dir,
                offline=offline,
                cache_dir=cache_dir,
            )
            saved_agentview = _copy_and_verify_frame(agentview_src, out_dir, ep_uid, turn_idx, "agentview")
            saved_wrist = _copy_and_verify_frame(wrist_src, out_dir, ep_uid, turn_idx, "wrist")

            clean_text = IMAGE_PLACEHOLDER_SPLIT_RE.sub("", raw_content).replace("<image>", "").strip()
            out_messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": clean_text},
                        {"type": "image", "image": saved_agentview},
                        {"type": "image", "image": saved_wrist},
                    ],
                }
            )
        elif role == "assistant":
            restored = _sanitize_text(native_asst_by_msg_idx.get(msg_idx, raw_content)).strip()
            if not restored:
                raise ValueError(f"Episode {ep_key} msg {msg_idx}: empty assistant content")
            supervise_indices.append(len(out_messages))
            out_messages.append({"role": "assistant", "content": restored})
            turn_idx += 1
        else:
            raise ValueError(f"Episode {ep_key} msg {msg_idx}: unexpected role {role!r}")

    if img_cursor != len(final_images):
        raise ValueError(
            f"Episode {ep_key}: image count mismatch ({img_cursor} consumed vs {len(final_images)} declared)"
        )

    return {
        "uid": ep_uid,
        "messages": out_messages,
        "supervise": supervise_indices,
        "meta": {
            "benchmark": "libero",
            "suite": suite,
            "task": f"{suite}/task_{task_id:02d}",
            "task_id": task_id,
            "trial_id": trial_id,
            "task_key": str(meta.get("task_key") or ""),
            "instruction": instruction,
            "layout_id": layout_id,
            "split": ep_split,
            "success": bool(meta.get("success", True)),
            "source_episode": ep_key,
            "source_dataset": HF_DATASET_ID,
            "source_revision": revision,
            "num_turns": len(supervise_indices),
            "num_prefix_rows_stitched": len(ordered),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert Demomasterlqx/libero_rua_data_v1 into ShareRUA Chat-JSON format."
    )
    parser.add_argument("--out", type=Path, required=True, help="Output staging directory")
    parser.add_argument(
        "--limit",
        type=int,
        default=4,
        help="Maximum episodes to convert in sample mode (default: 4; ignored with --all)",
    )
    parser.add_argument("--all", action="store_true", help="Convert all 375 successful episodes")
    parser.add_argument(
        "--jsonl-file",
        default=DEFAULT_JSONL_FILE,
        help="Upstream JSONL file inside the HF repo (default: success.jsonl)",
    )
    parser.add_argument("--revision", default=PINNED_REVISION, help="Pinned Hugging Face revision")
    parser.add_argument("--source-dir", type=Path, default=None, help="Local HF dataset snapshot directory")
    parser.add_argument("--offline", action="store_true", help="Disallow network downloads (requires --source-dir)")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional local cache directory")
    parser.add_argument(
        "--max-per-layout",
        type=int,
        default=DEFAULT_MAX_PER_LAYOUT,
        help="Per-layout episode cap (default: 10)",
    )
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    jsonl_path = _fetch_hf_file(
        args.jsonl_file,
        revision=args.revision,
        source_dir=args.source_dir,
        offline=args.offline,
        cache_dir=args.cache_dir,
    )

    by_episode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            ep_key = str((row.get("meta") or {}).get("episode") or "")
            if not ep_key:
                continue
            by_episode[ep_key].append(row)

    all_keys = sorted(by_episode.keys())
    if args.all:
        selected_keys = all_keys
    else:
        preferred = [k for k in DEFAULT_SAMPLE_EPISODES if k in by_episode]
        remaining = [k for k in all_keys if k not in set(preferred)]
        selected_keys = (preferred + remaining)[: max(1, args.limit)]

    layout_counts: Counter[str] = Counter()
    converted: list[dict[str, Any]] = []
    for ep_key in selected_keys:
        ep_rows = by_episode[ep_key]
        env_args = _parse_env_args(ep_rows[0].get("meta") or {})
        layout_id = f"{env_args.get('suite')}/task_{int(env_args.get('task_id', -1)):02d}/trial_{int(env_args.get('trial_id', -1)):02d}"
        if layout_counts[layout_id] >= args.max_per_layout:
            continue
        record = _convert_episode(
            ep_key,
            ep_rows,
            out_dir=args.out,
            revision=args.revision,
            source_dir=args.source_dir,
            offline=args.offline,
            cache_dir=args.cache_dir,
        )
        layout_counts[layout_id] += 1
        converted.append(record)

    rollouts_path = args.out / "rollouts.jsonl"
    with rollouts_path.open("w", encoding="utf-8") as out_fh:
        for rec in converted:
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Copy adjacent contract.json and submission.json if invoked from contributions/<slug>/
    script_dir = Path(__file__).resolve().parent
    for fname in ("contract.json", "submission.json"):
        src = script_dir / fname
        dst = args.out / fname
        if src.exists():
            shutil.copy2(src, dst)

    splits = Counter(rec["meta"]["split"] for rec in converted)
    turns = sum(rec["meta"]["num_turns"] for rec in converted)
    print(
        f"Converted {len(converted)} episodes ({turns} supervised turns; splits={dict(splits)}) "
        f"into {rollouts_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
