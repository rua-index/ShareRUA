"""ArmnetBench v0.1 SO-101 real-robot adapter for ShareRUA (Custom + Adapter, Apache-2.0).

Converts the 915 verified strict-success (``success == 1``, ``success_class == "successful"``)
real-world SO-101 manipulation trajectories from the Apache-2.0 LeRobot v3.0 release
``armnet/armnetbench_v01_lerobot_so101`` at pinned revision
``1db69c82b589c7172ee31a6b8f7ef58d1fc2c663`` into ShareRUA multi-turn
``rollouts.jsonl`` + ``frames/`` format.

Requirements:
    Python 3.9+ with ``pyarrow``, ``av`` (PyAV), and ``Pillow`` installed
    (e.g., ``uv run --with pyarrow --with av --with pillow python ...``).

Usage:
    # Convert the 5-episode SHA-256 verified review sample (downloads ~114 MB):
    uv run --with pyarrow --with av --with pillow python \\
        contributions/armnetbench-so101-adapter/converter.py \\
        --source workspace/armnetbench-so101-adapter/source \\
        --download \\
        --out workspace/armnetbench-so101-adapter/staging

    # Convert all 915 verified strict-success episodes across all 8 tasks:
    uv run --with pyarrow --with av --with pillow python \\
        contributions/armnetbench-so101-adapter/converter.py \\
        --source workspace/armnetbench-so101-adapter/source \\
        --download --all \\
        --out workspace/armnetbench-so101-adapter/staging_all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path
from typing import Any

HF_DATASET_ID = "armnet/armnetbench_v01_lerobot_so101"
HF_REVISION = "1db69c82b589c7172ee31a6b8f7ef58d1fc2c663"
HF_RESOLVE_ROOT = (
    f"https://huggingface.co/datasets/{HF_DATASET_ID}/resolve/{HF_REVISION}"
)

CONTROL_FPS = 20.0

# Five verified strict-success episodes spanning 3 real-world SO-101 tasks and both
# human teleoperation (1859, 1860, 2198, 2208) and closed-loop pi0 VLA rollouts (2418).
SAMPLE_EPISODES: tuple[int, ...] = (1859, 1860, 2198, 2208, 2418)

CAMERAS: tuple[tuple[str, str], ...] = (
    ("front_rgb", "observation.images.front"),
    ("top_rgb", "observation.images.top"),
    ("wrist_rgb", "observation.images.wrist"),
)

PINNED_SHA256: dict[str, str] = {
    "meta/info.json": "2bba6714747f578d6d5afe0376e6dd001e59dcdd600f2d70d8cbdd98a74a8cab",
    "meta/tasks.parquet": "8c9c3638070217c2181bf47ff93fda69722c7386a75eb83465ba8280c93a752f",
    "meta/episodes/chunk-000/file-000.parquet": "13500b8e45ec14536dfb2a4bbe29f1be70de7bae521db094c498bb6bcd710b45",
    "data/chunk-000/file-079.parquet": "fd4e317f99eba8e8556ae8274a41bdabdf9b2dd4756adba0315a752e599a7135",
    "videos/observation.images.front/chunk-000/file-092.mp4": "27b5d76e042e93f5983c74249459ce3c0956db78a41252b6e49062aef7630c87",
    "videos/observation.images.top/chunk-000/file-121.mp4": "2e7b0edb8648a5cb6d04540856388459c0b9f599c64b66191e0d661cbb9b30f9",
    "videos/observation.images.wrist/chunk-000/file-125.mp4": "ae674173138d4af832e83cd3ac24363739ff679dfeccb4ca8763d195c8780c9a",
    "data/chunk-000/file-099.parquet": "3a4dde0b110eae2868efd10cdafb91b772245289face9be0685c18a902da6d50",
    "videos/observation.images.front/chunk-000/file-121.mp4": "9b4d4edeff2c2bd6240517c8cb56c092fd36443d5feebb5c6e0bcfea0481a67e",
    "videos/observation.images.top/chunk-000/file-158.mp4": "fe5da9ba04218db130d2d516a80c2905cd16bb854d81ec0c51a0f7466c2137bc",
    "videos/observation.images.wrist/chunk-000/file-160.mp4": "b67aacfe2c8d29369fa047051109ee65fda321156cd49dfe35aabd0a22ec7c84",
    "data/chunk-000/file-102.parquet": "ed68f11e6dc3122aa5c2e5ffbee8dd78e002bcf0a02010b6fc84a12994f5ed0a",
    "videos/observation.images.front/chunk-000/file-124.mp4": "cccf2886e08eff4211e47f25d093c83d76c4ab139c83c5ef75b9e938c9b3b5df",
    "videos/observation.images.top/chunk-000/file-161.mp4": "32a49c918532a6619953327bbbebce5144dba66c3385e480a66343e1b3c270fa",
    "videos/observation.images.wrist/chunk-000/file-163.mp4": "6e7fa3f72b11b79f32cd3a349c0610f28b2c66eaa4ae0c52cd0439f0599300c5",
    "data/chunk-000/file-113.parquet": "94eff49de7312b77d9b2ad2d15d9d82274b1ca113ce2212769efec18e7375e36",
    "videos/observation.images.front/chunk-000/file-136.mp4": "a67707933b181e50580689af3df3638d3bd43c7ee88d88aaff389bb3d91a84cb",
    "videos/observation.images.top/chunk-000/file-173.mp4": "3127716cf615372918bf426316edb8c9f45e40cb464e7479adfc3238bea4a85d",
    "videos/observation.images.wrist/chunk-000/file-176.mp4": "f246ce829e6487b3b2694f73bd13fe790e02e9b9ab753579877c92c9204b2677",
}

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
    """Return local path to ``rel_path``, downloading and verifying SHA-256 if pinned."""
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
            url, headers={"User-Agent": "sharerua-armnetbench-so101-adapter/1.0"}
        )
        with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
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


def _round_list(values: list[float], ndigits: int = 3) -> list[float]:
    return [round(float(v), ndigits) for v in values]


def load_episodes_index(episodes_parquet: Path) -> dict[int, dict[str, Any]]:
    """Load episode metadata from LeRobot v3.0 ``meta/episodes/chunk-000/file-000.parquet``."""
    import pyarrow.parquet as pq  # type: ignore

    tbl = pq.read_table(episodes_parquet)
    index: dict[int, dict[str, Any]] = {}
    for i in range(tbl.num_rows):
        ep_idx = int(tbl["episode_index"][i].as_py())
        tasks = tbl["tasks"][i].as_py() or []
        videos: dict[str, tuple[str, float, float]] = {}
        for cam_id, video_key in CAMERAS:
            v_chunk = int(tbl[f"videos/{video_key}/chunk_index"][i].as_py())
            v_file = int(tbl[f"videos/{video_key}/file_index"][i].as_py())
            t0 = float(tbl[f"videos/{video_key}/from_timestamp"][i].as_py())
            t1 = float(tbl[f"videos/{video_key}/to_timestamp"][i].as_py())
            v_rel = f"videos/{video_key}/chunk-{v_chunk:03d}/file-{v_file:03d}.mp4"
            videos[cam_id] = (v_rel, t0, t1)

        d_chunk = int(tbl["data/chunk_index"][i].as_py())
        d_file = int(tbl["data/file_index"][i].as_py())
        index[ep_idx] = {
            "episode_index": ep_idx,
            "instruction": str(tasks[0]) if tasks else f"armnetbench_task_{ep_idx}",
            "length": int(tbl["length"][i].as_py()),
            "success": int(tbl["success"][i].as_py()),
            "success_class": str(tbl["success_class"][i].as_py()),
            "policy_type": str(tbl["policy_type"][i].as_py()),
            "policy_repo_id": str(tbl["policy_repo_id"][i].as_py() or ""),
            "data_path": f"data/chunk-{d_chunk:03d}/file-{d_file:03d}.parquet",
            "videos": videos,
        }
    return index


def read_episode_rows(
    parquet_path: Path,
    ep_idx: int,
    cache: dict[Path, dict[int, list[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    """Read and cache per-episode rows from a LeRobot v3.0 data shard."""
    if parquet_path not in cache:
        import pyarrow.parquet as pq  # type: ignore

        cols = [
            "episode_index",
            "frame_index",
            "timestamp",
            "observation.state",
            "action",
            "next.reward",
            "next.done",
        ]
        tbl = pq.read_table(parquet_path, columns=cols)
        data = tbl.to_pydict()
        grouped: dict[int, list[dict[str, Any]]] = {}
        for i in range(tbl.num_rows):
            eid = int(data["episode_index"][i])
            grouped.setdefault(eid, []).append({c: data[c][i] for c in cols})
        for rows in grouped.values():
            rows.sort(key=lambda r: int(r["frame_index"]))
        cache[parquet_path] = grouped
    rows = cache[parquet_path].get(ep_idx)
    if not rows:
        raise ValueError(f"Episode {ep_idx} not found in {parquet_path}")
    return rows


def extract_video_frames(
    video_path: Path,
    *,
    from_timestamp: float,
    target_step_offsets: list[tuple[int, float]],
    out_paths: dict[int, Path],
    jpeg_quality: int = 90,
) -> None:
    """Decode exact frames at ``from_timestamp + rel_ts`` in a single sequential pass."""
    import av  # type: ignore

    targets = sorted(
        (from_timestamp + rel_ts, step_idx) for step_idx, rel_ts in target_step_offsets
    )
    if not targets:
        return

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        time_base = float(stream.time_base)
        # Seek slightly before the first target timestamp for fast access in packed MP4s.
        first_ts = max(0.0, targets[0][0] - 0.5)
        if first_ts > 0.0:
            container.seek(int(first_ts / time_base), stream=stream, any_frame=False, backward=True)

        target_i = 0
        last_frame = None
        last_time = -1.0
        half_step = 0.5 / CONTROL_FPS

        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            cur_time = float(frame.pts * time_base)
            while target_i < len(targets) and cur_time >= targets[target_i][0] - half_step:
                t_sec, step_idx = targets[target_i]
                chosen = frame
                if last_frame is not None and abs(last_time - t_sec) < abs(cur_time - t_sec):
                    chosen = last_frame
                img = chosen.to_image()
                out_path = out_paths[step_idx]
                out_path.parent.mkdir(parents=True, exist_ok=True)
                img.save(out_path, format="JPEG", quality=jpeg_quality)
                target_i += 1
            last_frame = frame
            last_time = cur_time
            if target_i >= len(targets):
                break

        if target_i < len(targets) and last_frame is not None:
            img = last_frame.to_image()
            while target_i < len(targets):
                _, step_idx = targets[target_i]
                out_path = out_paths[step_idx]
                out_path.parent.mkdir(parents=True, exist_ok=True)
                img.save(out_path, format="JPEG", quality=jpeg_quality)
                target_i += 1

    missing = [step_idx for _, step_idx in targets if not out_paths[step_idx].is_file()]
    if missing:
        raise RuntimeError(f"Failed to decode frames {missing} from {video_path}")


def convert_episode(
    *,
    ep_meta: dict[str, Any],
    rows: list[dict[str, Any]],
    source_dir: Path,
    frames_root: Path,
    chunk_size: int,
    download: bool,
    offline: bool,
) -> dict[str, Any]:
    """Convert one verified strict-success ArmnetBench SO-101 episode."""
    ep_idx = int(ep_meta["episode_index"])
    instruction = str(ep_meta["instruction"])
    if ep_meta["success"] != 1 or ep_meta["success_class"] != "successful":
        raise ValueError(
            f"Episode {ep_idx} is not strict success (success={ep_meta['success']}, "
            f"success_class={ep_meta['success_class']!r})"
        )

    turn_starts = list(range(0, len(rows), chunk_size))
    step_offsets = [(int(rows[s]["frame_index"]), float(rows[s]["timestamp"])) for s in turn_starts]

    ep_dir = frames_root / f"ep{ep_idx:06d}"
    ep_dir.mkdir(parents=True, exist_ok=True)

    # Decode synchronized tri-camera RGB frames for every turn start.
    for cam_id, _ in CAMERAS:
        v_rel, t0, _ = ep_meta["videos"][cam_id]
        v_path = ensure_file(source_dir, v_rel, download=download, offline=offline)
        out_paths = {
            step_idx: ep_dir / f"t{step_idx:04d}_{cam_id}.jpg"
            for step_idx, _ in step_offsets
        }
        extract_video_frames(
            v_path,
            from_timestamp=t0,
            target_step_offsets=step_offsets,
            out_paths=out_paths,
        )

    system_prompt = (
        f"Task: {instruction}\n"
        "Embodiment: LeRobot SO-101 single-arm tabletop robot (ArmnetBench v0.1, 20 Hz).\n"
        f"Action protocol: Output a JSON object with key 'actions' containing up to {chunk_size} "
        "sequential absolute joint-target steps in robot_joint_space, each with keys "
        "arm_joint_target_norm (5 calibrated Feetech STS3215 arm joints in [-100, 100]) "
        "and gripper_target_pct (gripper opening percentage in [0, 100])."
    )

    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    supervise: list[int] = []

    for start in turn_starts:
        row = rows[start]
        step_idx = int(row["frame_index"])
        ts = float(row["timestamp"])
        state = [float(x) for x in row["observation.state"]]
        if len(state) != 6:
            raise ValueError(f"Episode {ep_idx} step {step_idx}: expected 6-dim state, got {len(state)}")

        cam_rels = [f"frames/ep{ep_idx:06d}/t{step_idx:04d}_{cam_id}.jpg" for cam_id, _ in CAMERAS]
        state_obj = {
            "arm_joint_pos_norm": _round_list(state[0:5], 3),
            "gripper_pos_pct": round(state[5], 3),
        }
        user_text = (
            f"Step {step_idx} ({ts:.2f}s)\n"
            "Camera order: [front_rgb, top_rgb, wrist_rgb]\n"
            f"State: {json.dumps(state_obj, separators=(',', ':'))}"
        )
        messages.append(
            {
                "role": "user",
                "content": [
                    *({"type": "image", "image": rel} for rel in cam_rels),
                    {"type": "text", "text": user_text},
                ],
            }
        )

        chunk_actions = []
        for sub in rows[start : start + chunk_size]:
            act = [float(x) for x in sub["action"]]
            if len(act) != 6:
                raise ValueError(f"Episode {ep_idx}: expected 6-dim action, got {len(act)}")
            chunk_actions.append(
                {
                    "arm_joint_target_norm": _round_list(act[0:5], 3),
                    "gripper_target_pct": round(act[5], 3),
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
        "uid": f"armnetbench_so101_ep{ep_idx:06d}",
        "messages": messages,
        "supervise": supervise,
        "meta": {
            "benchmark": "real_humanoid_umi",
            "suite_or_task": instruction,
            "layout_id": f"armnetbench_so101_ep{ep_idx:06d}",
            "split": "train",
            "success": True,
            "outcome_tier": "success_complete",
            "policy_type": ep_meta["policy_type"],
            "policy_repo_id": ep_meta["policy_repo_id"],
            "source_episode_index": ep_idx,
            "source_frame_count": len(rows),
            "chunk_size": chunk_size,
            "source_hf_dataset": HF_DATASET_ID,
            "source_hf_revision": HF_REVISION,
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert ArmnetBench v0.1 SO-101 strict-success LeRobot v3.0 episodes into ShareRUA format."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Directory holding (or caching) the upstream LeRobot v3.0 snapshot.",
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
        help="Convert all 915 verified strict-success episodes instead of the 5-episode review sample.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=20,
        help="Number of 20 Hz steps packed into each assistant turn (default: 20 = 1.0 s).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.chunk_size < 1:
        raise SystemExit("--chunk-size must be >= 1")

    ensure_file(args.source, "meta/info.json", download=args.download, offline=args.offline)
    ensure_file(args.source, "meta/tasks.parquet", download=args.download, offline=args.offline)
    ep_meta_path = ensure_file(
        args.source,
        "meta/episodes/chunk-000/file-000.parquet",
        download=args.download,
        offline=args.offline,
    )
    ep_index = load_episodes_index(ep_meta_path)

    if args.all:
        selected = sorted(
            eid
            for eid, m in ep_index.items()
            if m["success"] == 1 and m["success_class"] == "successful"
        )
    else:
        selected = list(SAMPLE_EPISODES)

    args.out.mkdir(parents=True, exist_ok=True)
    frames_root = args.out / "frames"
    frames_root.mkdir(parents=True, exist_ok=True)

    rollouts_path = args.out / "rollouts.jsonl"
    shard_cache: dict[Path, dict[int, list[dict[str, Any]]]] = {}
    written = 0
    total_turns = 0

    with rollouts_path.open("w", encoding="utf-8") as out_f:
        for ep_idx in selected:
            meta = ep_index[ep_idx]
            pq_path = ensure_file(
                args.source,
                meta["data_path"],
                download=args.download,
                offline=args.offline,
            )
            rows = read_episode_rows(pq_path, ep_idx, shard_cache)
            record = convert_episode(
                ep_meta=meta,
                rows=rows,
                source_dir=args.source,
                frames_root=frames_root,
                chunk_size=args.chunk_size,
                download=args.download,
                offline=args.offline,
            )
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            total_turns += len(record["supervise"])

    for meta_name in ("contract.json", "submission.json", "converter.py"):
        src_meta = ADAPTER_DIR / meta_name
        if src_meta.is_file():
            shutil.copy2(src_meta, args.out / meta_name)

    print(
        f"Converted {written} ArmnetBench SO-101 strict-success episodes "
        f"({total_turns} supervised turns) into {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
