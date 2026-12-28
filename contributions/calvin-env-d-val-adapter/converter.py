"""CALVIN Env D validation adapter for ShareRUA (Custom + Adapter, MIT License).

Converts the official CALVIN Env D validation split (episodes 22966..24052,
1,087 trajectories) from the MIT-licensed LeRobot v2.1 Parquet release
``fywang/calvin-task-ABCD-D-lerobot`` at pinned revision
``ab479911f329e14555a4988778b2514a897bbb82`` into ShareRUA multi-turn
``rollouts.jsonl`` + ``frames/`` format.

Requirements:
    Python 3.9+ with either ``pyarrow`` or ``duckdb`` installed.

Usage:
    # Convert the 5-episode SHA-256 verified review sample (downloads ~14 MB):
    python3 contributions/calvin-env-d-val-adapter/converter.py \\
        --source workspace/calvin-env-d-val-adapter/source \\
        --download \\
        --out workspace/calvin-env-d-val-adapter/staging

    # Convert all 1,087 Env D validation episodes:
    python3 contributions/calvin-env-d-val-adapter/converter.py \\
        --source workspace/calvin-env-d-val-adapter/source \\
        --download --all \\
        --out workspace/calvin-env-d-val-adapter/staging_all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path
from typing import Any

HF_DATASET_ID = "fywang/calvin-task-ABCD-D-lerobot"
HF_REVISION = "ab479911f329e14555a4988778b2514a897bbb82"
HF_RESOLVE_ROOT = (
    f"https://huggingface.co/datasets/{HF_DATASET_ID}/resolve/{HF_REVISION}"
)

# Official validation split range declared in upstream meta/info.json.
VAL_EPISODE_START = 22966
VAL_EPISODE_END = 24053  # exclusive -> 1,087 episodes

# CALVIN relative-action physical step scales (verified r=1.000000 against state[t+1]-state[t]).
POS_SCALE_M = 0.02
ROT_SCALE_RAD = 0.05

# Five diverse Env D validation episodes spanning five distinct CALVIN task families.
SAMPLE_EPISODES: tuple[int, ...] = (22966, 22968, 22970, 22972, 22983)

PINNED_SHA256: dict[str, str] = {
    "meta/info.json": "3905699982a09ec81367fd61f7c8adb71f626dab5b2ed47f357363b8980fca42",
    "meta/tasks.jsonl": "fed8b8db86b4a45ef30a6748694fbd5c64e6c3296237cce793a344daf576fd7e",
    "meta/episodes.jsonl": "debdfb038fd8ebb2812d48ec465ffa7c2ca2e0c4c88d7b4797f19e9b8128a735",
    "data/chunk-022/episode_022966.parquet": "f86392046f0b2f9742b8604173d68707d237d06c7a61a5dcfa67e51ee571a60b",
    "data/chunk-022/episode_022968.parquet": "344101f749827120b4a896b6c699ec3af47184dfe022d6ce7752a03e9dc90342",
    "data/chunk-022/episode_022970.parquet": "5022a393074b2ae33d293e18421665634f31788b9e723070da071eb2d93c9630",
    "data/chunk-022/episode_022972.parquet": "b253d56ed88231f09a52df0c381d00573c052828ed67769bf431c733fcdb713a",
    "data/chunk-022/episode_022983.parquet": "459f24ce35a97c7e114f10658c26c2163d3cd7fb39dfcc76d56bafc5a44123d1",
}

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
ADAPTER_DIR = Path(__file__).resolve().parent


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_file(
    source_dir: Path,
    rel_path: str,
    *,
    download: bool,
    offline: bool,
) -> Path:
    """Return a local path to ``rel_path``, downloading and verifying SHA-256 if pinned."""
    dst = source_dir / rel_path
    if not dst.is_file():
        if offline or not download:
            raise FileNotFoundError(
                f"Missing {dst}. Re-run with --download or place the upstream snapshot under {source_dir}."
            )
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"{HF_RESOLVE_ROOT}/{rel_path}"
        tmp = dst.with_name(dst.name + ".part")
        req = urllib.request.Request(
            url, headers={"User-Agent": "sharerua-calvin-env-d-val-adapter/1.0"}
        )
        with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
        tmp.replace(dst)

    expected = PINNED_SHA256.get(rel_path)
    if expected is not None:
        actual = _sha256_file(dst)
        if actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for {rel_path}: expected {expected}, got {actual}"
            )
    return dst


def read_episode_parquet(path: Path) -> list[dict[str, Any]]:
    """Read one LeRobot v2.1 CALVIN episode Parquet file using pyarrow or duckdb."""
    cols = [
        "frame_index",
        "timestamp",
        "observation.state",
        "action",
        "observation.images.top",
        "observation.images.wrist",
    ]
    try:
        import pyarrow.parquet as pq  # type: ignore

        table = pq.read_table(path, columns=cols)
        data = table.to_pydict()
        n = table.num_rows
        return [{c: data[c][i] for c in cols} for i in range(n)]
    except ImportError:
        pass

    try:
        import duckdb  # type: ignore

        con = duckdb.connect()
        quoted = ", ".join(f'"{c}"' for c in cols)
        rows = con.execute(
            f"SELECT {quoted} FROM '{path.as_posix()}' ORDER BY frame_index"
        ).fetchall()
        con.close()
        return [dict(zip(cols, r)) for r in rows]
    except ImportError as exc:
        raise RuntimeError(
            "Install either 'pyarrow' or 'duckdb' to read LeRobot Parquet episodes."
        ) from exc


def _round_list(values: list[float], ndigits: int = 5) -> list[float]:
    return [round(float(v), ndigits) for v in values]


def _extract_png_bytes(cell: Any, label: str) -> bytes:
    if isinstance(cell, dict) and isinstance(cell.get("bytes"), (bytes, bytearray)):
        raw = bytes(cell["bytes"])
    elif isinstance(cell, (bytes, bytearray)):
        raw = bytes(cell)
    else:
        raise ValueError(f"Unsupported image cell format for {label}: {type(cell)}")
    if not raw.startswith(PNG_MAGIC):
        raise ValueError(f"Expected PNG bytes for {label}, got {raw[:8]!r}")
    return raw


def _episode_rel_path(ep_idx: int) -> str:
    chunk = ep_idx // 1000
    return f"data/chunk-{chunk:03d}/episode_{ep_idx:06d}.parquet"


def convert_episode(
    *,
    ep_idx: int,
    instruction: str,
    rows: list[dict[str, Any]],
    frames_root: Path,
    chunk_size: int,
) -> dict[str, Any]:
    """Convert one CALVIN Env D validation episode into a ShareRUA rollout record."""
    if not rows:
        raise ValueError(f"Episode {ep_idx} has 0 frames")

    ep_dir = frames_root / f"ep{ep_idx:06d}"
    ep_dir.mkdir(parents=True, exist_ok=True)

    system_prompt = (
        f"Task: {instruction}\n"
        "Embodiment: Franka Panda single-arm tabletop robot (CALVIN Env D, 10 Hz).\n"
        f"Action protocol: Output a JSON object with key 'actions' containing up to {chunk_size} "
        "sequential world-frame delta EEF steps, each with keys eef_delta_m (3, m), "
        "eef_rot_euler_delta_rad (3, rad), and gripper_cmd (+1.0 open, -1.0 close)."
    )

    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    supervise: list[int] = []

    for start in range(0, len(rows), chunk_size):
        row = rows[start]
        step_idx = int(row["frame_index"])
        ts = float(row["timestamp"])
        state = [float(x) for x in row["observation.state"]]
        if len(state) != 15:
            raise ValueError(f"Episode {ep_idx} step {step_idx}: expected 15-dim state, got {len(state)}")

        static_name = f"frames/ep{ep_idx:06d}/t{step_idx:02d}_static_rgb.png"
        wrist_name = f"frames/ep{ep_idx:06d}/t{step_idx:02d}_gripper_rgb.png"
        (frames_root.parent / static_name).write_bytes(
            _extract_png_bytes(row["observation.images.top"], static_name)
        )
        (frames_root.parent / wrist_name).write_bytes(
            _extract_png_bytes(row["observation.images.wrist"], wrist_name)
        )

        state_obj = {
            "eef_pos_m": _round_list(state[0:3], 5),
            "eef_euler_xyz_rad": _round_list(state[3:6], 5),
            "gripper_width_m": round(state[6], 5),
            "joint_pos_rad": _round_list(state[7:14], 5),
            "gripper_state": round(state[14], 1),
        }
        user_text = (
            f"Step {step_idx} ({ts:.2f}s)\n"
            "Camera order: [static_rgb, gripper_rgb]\n"
            f"State: {json.dumps(state_obj, separators=(',', ':'))}"
        )
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": static_name},
                    {"type": "image", "image": wrist_name},
                    {"type": "text", "text": user_text},
                ],
            }
        )

        chunk_actions = []
        for sub in rows[start : start + chunk_size]:
            act = [float(x) for x in sub["action"]]
            if len(act) != 7:
                raise ValueError(f"Episode {ep_idx}: expected 7-dim action, got {len(act)}")
            chunk_actions.append(
                {
                    "eef_delta_m": _round_list([act[0] * POS_SCALE_M, act[1] * POS_SCALE_M, act[2] * POS_SCALE_M], 5),
                    "eef_rot_euler_delta_rad": _round_list([act[3] * ROT_SCALE_RAD, act[4] * ROT_SCALE_RAD, act[5] * ROT_SCALE_RAD], 5),
                    "gripper_cmd": round(act[6], 1),
                }
            )
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps({"actions": chunk_actions}, separators=(",", ":")),
            }
        )
        supervise.append(len(messages) - 1)

    return {
        "uid": f"calvin_env_d_val_ep{ep_idx:06d}",
        "messages": messages,
        "supervise": supervise,
        "meta": {
            "benchmark": "calvin",
            "suite_or_task": instruction,
            "layout_id": f"calvin_env_d_ep{ep_idx:06d}",
            "split": "eval",
            "success": True,
            "outcome_tier": "success_complete",
            "source_episode_index": ep_idx,
            "source_frame_count": len(rows),
            "chunk_size": chunk_size,
            "source_hf_dataset": HF_DATASET_ID,
            "source_hf_revision": HF_REVISION,
        },
    }


def load_episode_instructions(episodes_jsonl: Path) -> dict[int, str]:
    mapping: dict[int, str] = {}
    with episodes_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ep_idx = int(rec["episode_index"])
            if VAL_EPISODE_START <= ep_idx < VAL_EPISODE_END:
                tasks = rec.get("tasks") or []
                mapping[ep_idx] = str(tasks[0]) if tasks else f"calvin_task_{ep_idx}"
    return mapping


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert CALVIN Env D validation LeRobot Parquet episodes into ShareRUA format."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Directory holding (or caching) the upstream LeRobot v2.1 snapshot.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Fresh output directory for rollouts.jsonl, frames/, contract.json, and submission.json.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download missing pinned files from Hugging Face.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Prohibit network access and require all source files locally.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Convert all 1,087 Env D validation episodes instead of the 5-episode review sample.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=4,
        help="Number of 10 Hz steps packed into each assistant turn (default: 4).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.chunk_size < 1:
        raise SystemExit("--chunk-size must be >= 1")

    ensure_file(args.source, "meta/info.json", download=args.download, offline=args.offline)
    ensure_file(args.source, "meta/tasks.jsonl", download=args.download, offline=args.offline)
    episodes_meta = ensure_file(
        args.source, "meta/episodes.jsonl", download=args.download, offline=args.offline
    )
    instructions = load_episode_instructions(episodes_meta)

    selected = (
        list(range(VAL_EPISODE_START, VAL_EPISODE_END))
        if args.all
        else list(SAMPLE_EPISODES)
    )

    args.out.mkdir(parents=True, exist_ok=True)
    frames_root = args.out / "frames"
    frames_root.mkdir(parents=True, exist_ok=True)

    rollouts_path = args.out / "rollouts.jsonl"
    written = 0
    total_turns = 0
    with rollouts_path.open("w", encoding="utf-8") as out_f:
        for ep_idx in selected:
            rel = _episode_rel_path(ep_idx)
            pq_path = ensure_file(
                args.source, rel, download=args.download, offline=args.offline
            )
            rows = read_episode_parquet(pq_path)
            record = convert_episode(
                ep_idx=ep_idx,
                instruction=instructions[ep_idx],
                rows=rows,
                frames_root=frames_root,
                chunk_size=args.chunk_size,
            )
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            total_turns += len(record["supervise"])

    for meta_name in ("contract.json", "submission.json"):
        src_meta = ADAPTER_DIR / meta_name
        if src_meta.is_file():
            shutil.copy2(src_meta, args.out / meta_name)

    print(
        f"Converted {written} CALVIN Env D validation episodes ({total_turns} supervised turns) into {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
