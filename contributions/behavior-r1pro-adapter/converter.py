"""Inspect official BEHAVIOR Challenge R1Pro demonstrations locally.

Requires Python 3.10+, pyarrow, ffmpeg and ffprobe on PATH.
With contract.json and submission.json alongside this file, run:
    python converter.py --source demos --download --out review
    python converter.py --source demos --out complete --dense
Install huggingface_hub only for --download. Omit that option for offline use.
The default samples 24 windows per episode for review. The dense mode
keeps all complete, nonoverlapping five-step chunks. Neither mode simulates.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
CAMERAS = ("head", "left_wrist", "right_wrist")
EPISODES = (10, 20, 30)
HASHES = {
    "data/task-0000/episode_00000010.parquet": "4cfcecfed5f9180fbb07a31fc420b4165e4dbeef76a8e7483564827db9756057",
    "data/task-0000/episode_00000020.parquet": "f98047711c500f99f0e7d1ac835ee22edf0c9273bd7f79c3fb351780e6193dd9",
    "data/task-0000/episode_00000030.parquet": "944af259732343a61c00043603fcbe6dbee0caadd89514c49a23bac20061b1d0",
    "meta/episodes.jsonl": "d0679cb99881a8d6935db2f98475e88334d37838f1afc34bb2cf1b2fa437b35c",
    "videos/task-0000/observation.images.rgb.head/episode_00000010.mp4": "88a55fcfc8490eae4e234f227120fcf3f8d347a7504e308886650f7739353d49",
    "videos/task-0000/observation.images.rgb.head/episode_00000020.mp4": "9ac382854e46771828d0630a37efa79a7aa39868fa28efcbdf117f34df6ca698",
    "videos/task-0000/observation.images.rgb.head/episode_00000030.mp4": "b252287ab5ea1098c5dff7c3ede49ff68cd462abc1dc705301a822e77ba4bdf5",
    "videos/task-0000/observation.images.rgb.left_wrist/episode_00000010.mp4": "fd9441457c5e28f770b646e31cc6dd711a8481a7f003e1cb4b4b0dffa4a40089",
    "videos/task-0000/observation.images.rgb.left_wrist/episode_00000020.mp4": "f689a892d477da6fa4c294f7cdc691280d8ce37b37751acf53b366e2494dfac9",
    "videos/task-0000/observation.images.rgb.left_wrist/episode_00000030.mp4": "aa5dde84497a641696147a6d3920f27e9751b0e0d898c90866394f0947012169",
    "videos/task-0000/observation.images.rgb.right_wrist/episode_00000010.mp4": "bc435959126665ec34e32099a771546a78e6fb9e7ee77fea48f8ea678e5d6bbf",
    "videos/task-0000/observation.images.rgb.right_wrist/episode_00000020.mp4": "09829f7dc81e1bd3f167c3eee87a562e2356dea5a70d63cacb791141b5017682",
    "videos/task-0000/observation.images.rgb.right_wrist/episode_00000030.mp4": "49f88d4ac478a0306694184c7b2cfcae14bf6906c9a7bba0beaa32ea3bbeb556"
}


def rounded(values):
    return [float(Decimal(str(x)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
            for x in values]


def extract(video, folder, camera, indices, count):
    times = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "frame=best_effort_timestamp_time", "-of", "json", str(video)])
    stamps = json.loads(times)["frames"]
    if len(stamps) != count or any(
        abs(float(row["best_effort_timestamp_time"]) - t / 30) > 0.0001
        for t, row in enumerate(stamps)
    ):
        raise ValueError(f"Video clock mismatch in {video.name}, {camera}")
    select = "+".join(f"eq(n\\,{t})" for t in indices)
    if len(indices) == count // 5:
        select = r"not(mod(n\,5))"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(video),
        "-vf", f"select={select},scale=320:-2", "-vsync", "0", "-q:v", "3",
        "-frames:v", str(len(indices)), "-start_number", "0", str(folder / f"{camera}_%05d.jpg")], check=True)
    for i, t in enumerate(indices):
        (folder / f"{camera}_{i:05d}.jpg").rename(folder / f"t{t:05d}_{camera}.jpg")


def episode(source, out, meta, dense):
    ep = meta["episode_index"]
    name = f"episode_{ep:08d}"
    columns = ["index", "episode_index", "task_index", "timestamp", "observation.state", "action"]
    rows = pq.read_table(source / "data/task-0000" / f"{name}.parquet", columns=columns).to_pylist()
    if len(rows) != meta["length"]:
        raise ValueError(f"Bad length for {name}")
    for t, row in enumerate(rows):
        if (row["index"] != t or row["episode_index"] != ep or row["task_index"] != 0
                or abs(row["timestamp"] - t / 30) > 0.0001 or len(row["action"]) != 23
                or len(row["observation.state"]) < 234):
            raise ValueError(f"Unexpected source row at {name} frame {t}")
    chunks = len(rows) // 5
    indices = [5 * i for i in range(chunks)] if dense else [
        5 * (i * (chunks - 1) // 23) for i in range(24)]
    folder = out / "frames" / name
    folder.mkdir(parents=True)
    for camera in CAMERAS:
        video = source / f"videos/task-0000/observation.images.rgb.{camera}/{name}.mp4"
        extract(video, folder, camera, indices, len(rows))
    prompt = (meta["tasks"][0] + "\nAt each indicated source frame, return JSON with "
              "actions containing five native R1Pro commands in order at 30 Hz. "
              "Each row gives base velocity, torso, left arm and gripper, right arm and gripper.")
    messages = [{"role": "system", "content": prompt}]
    for t in indices:
        obs = rows[t]["observation.state"]
        state = {}
        for side, start in (("left", 186), ("right", 225)):
            for field, a, b in (("xyz", 0, 3), ("xyzw", 3, 7), ("fingers", 7, 9)):
                state[f"{side}_{field}"] = rounded(obs[start+a:start+b])
        parts = [{"type": "image", "image": f"frames/{name}/t{t:05d}_{c}.jpg"} for c in CAMERAS]
        parts.append({"type": "text", "text": f"Step {t}\nCamera order: head_rgb, left_wrist_rgb, "
                      f"right_wrist_rgb\nState: {json.dumps(state, allow_nan=False)}"})
        actions = [rounded(r["action"]) for r in rows[t:t+5]]
        messages.append({"role": "user", "content": parts})
        messages.append({"role": "assistant", "content": json.dumps({"actions": actions}, allow_nan=False)})
    return {"uid": f"behavior_radio_{name}", "messages": messages,
            "supervise": list(range(2, len(messages), 2)),
            "meta": {"episode_id": name, "benchmark": "behavior", "suite_or_task": "turning_on_radio",
                     "layout_id": "activity_instance_00", "split": "eval", "training_eligible": False,
                     "source_frames": len(rows), "chunk_starts": indices, "review_only": True}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    if args.download:
        from huggingface_hub import snapshot_download
        card = json.loads((HERE / "submission.json").read_text(encoding="utf-8"))
        snapshot_download(card["hf_dataset_id"], repo_type="dataset", revision=card["hf_revision"],
                          local_dir=args.source, allow_patterns=list(HASHES))
    for rel, expected in HASHES.items():
        if hashlib.sha256((args.source / rel).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected source digest for {rel}")
    with (args.source / "meta/episodes.jsonl").open(encoding="utf-8") as stream:
        episodes = {e["episode_index"]: e for e in map(json.loads, stream)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp) / "staging"
        stage.mkdir()
        for filename in ("submission.json", "contract.json"):
            shutil.copyfile(HERE / filename, stage / filename)
        with (stage / "rollouts.jsonl").open("w", encoding="utf-8") as stream:
            for ep in EPISODES:
                record = episode(args.source, stage, episodes[ep], args.dense)
                stream.write(json.dumps(record, allow_nan=False) + "\n")
        stage.rename(args.out)


if __name__ == "__main__":
    main()
