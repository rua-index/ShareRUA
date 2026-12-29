#!/usr/bin/env python3
"""Convert `TaichuAI/ZDTaichu5.1-RUA-SFT` (`data/robotwin/success/`) into ShareRUA format.

Author: Junhao Chen <yisuanwang@gmail.com> (SIGS, Tsinghua University)
Upstream dataset: https://huggingface.co/datasets/TaichuAI/ZDTaichu5.1-RUA-SFT (CC-BY-NC-4.0)

Each WebDataset TAR shard (`data/robotwin/success/train-00000.tar` .. `train-00009.tar`)
stores interleaved `<trajectory_id>.json` + `<trajectory_id>.<nnnn>.png` members in exact
image-reference order (`zdtaichu5.1-rua-sft-v1` schema). This converter:

1. Splits the initial `user` message at `# Task card` into a clean `system` prompt
   (control instructions, scoring, `RobotwinRobot` API reference) and a `user` turn
   carrying the `# Task card` state summary plus the 3 step-0 RGB camera frames
   (`head_camera`, `left_wrist`, `right_wrist`).
2. Preserves native `reasoning_content` verbatim on every assistant turn.
3. Parses `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>`
   into structured OpenAI-compatible `tool_calls` backed by top-level `tools` schemas
   (`python`, `finish`), and maps `<tool_response>` into paired `role: "tool"` messages.
4. Merges upstream `"Images returned by tool call <id> (...); they are not part of the
   text result."` follow-up messages directly into their paired `role: "tool"` receipt so
   tool-returned active camera frames (`robo.show(...)`, `display(...)`) stay coupled to
   their tool call while keeping every `user` image turn aligned to all 3 cameras.
5. Maps upstream per-turn `messages[].train == 1` directly onto ShareRUA `supervise`.

Usage:
  # Fast 5-task verified sample (streams shard 0 prefix + compact shard 9):
  python3 converter.py --out ./out --limit 5

  # Full 3,000-episode RoboTwin success subset across all 10 TAR shards:
  python3 converter.py --out ./out --all

  # Offline conversion from a local snapshot of TaichuAI/ZDTaichu5.1-RUA-SFT:
  python3 converter.py --source-dir /path/to/ZDTaichu5.1-RUA-SFT --out ./out --all --offline
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator

HF_REPO_ID = "TaichuAI/ZDTaichu5.1-RUA-SFT"
HF_REVISION = "e3c675bdc173602f71ea0a5b638a683747d8c50a"
IMAGE_TOKEN = "<|image|>"
SHARD_NAMES = [f"train-{i:05d}.tar" for i in range(10)]
SHARD_SUBDIR = "data/robotwin/success"

# Default 5-task sample spec: 4 distinct tasks from the opening 25 MB of shard 0
# (pure code-as-policy, <=42 turns each) + 1 distinct task from compact shard 9
# (VLA-assisted code-as-policy, 27 turns).
DEFAULT_SAMPLE_SHARDS = [
    ("train-00000.tar", 25_000_000, 4),
    ("train-00009.tar", None, 1),
]

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": (
                "Execute a Python cell in the persistent sandboxed RoboTwin notebook interpreter. "
                "Predefined globals include `robo` (RobotwinRobot), `np`, `math`, `time`, `log`, "
                "and `display`. Returns stdout, stderr, exception tracebacks, and any images "
                "displayed via `robo.show(...)` or `display(...)`."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code cell to execute in the persistent session.",
                    }
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Terminate the episode and report final completion status and summary.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["success", "failure", "stuck"],
                        "description": "Outcome reported by the agent.",
                    },
                    "summary": {
                        "type": "string",
                        "description": "Concise summary of physical actions taken and verification.",
                    },
                },
                "required": ["status", "summary"],
            },
        },
    },
]

TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*</tool_call>",
    re.DOTALL,
)
PARAM_RE = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.DOTALL)
TOOL_RESP_RE = re.compile(r"^\s*<tool_response>\s*(.*?)\s*</tool_response>\s*$", re.DOTALL)
TOOL_IMG_USER_RE = re.compile(
    r"^Images returned by tool call (\S+) \(([^)]+)\); they are not part of the text result\."
)
HOST_PATH_PATTERNS = [
    (re.compile(r"/Users/[A-Za-z0-9._-]+"), "/workspace"),
    (re.compile(r"/home/[A-Za-z0-9._-]+"), "/workspace"),
    (re.compile(r"/root(?=/|\b)"), "/workspace"),
    (re.compile(r"/mnt/[A-Za-z0-9._/-]+"), "/workspace"),
]
STRAY_THINK_RE = re.compile(r"</?think>", re.IGNORECASE)

_FFMPEG_BIN = shutil.which("ffmpeg")
try:
    from PIL import Image as _PILImage  # type: ignore
except ImportError:
    _PILImage = None


def _hf_endpoint() -> str:
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def _sanitize_text(text: str, *, strip_think: bool = False) -> str:
    out = text
    for pat, repl in HOST_PATH_PATTERNS:
        out = pat.sub(repl, out)
    if strip_think:
        out = STRAY_THINK_RE.sub("", out)
    return out


def _strip_single_edge_newlines(val: str) -> str:
    if val.startswith("\n"):
        val = val[1:]
    if val.endswith("\n"):
        val = val[:-1]
    return val


def _parse_tool_calls(
    raw_content: str,
    ep_short: str,
    turn_idx: int,
    preferred_id: str | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Parse XML-style `<tool_call>` blocks into OpenAI-compatible `tool_calls`."""
    calls: list[dict[str, Any]] = []
    spans: list[tuple[int, int]] = []

    for match_idx, m in enumerate(TOOL_CALL_RE.finditer(raw_content)):
        fn_name = m.group(1).strip()
        body = m.group(2)
        params: dict[str, Any] = {}
        for pm in PARAM_RE.finditer(body):
            pname = pm.group(1).strip()
            pval = _strip_single_edge_newlines(pm.group(2))
            if pname == "status":
                pval = pval.strip()
            params[pname] = _sanitize_text(pval)
        call_id = (
            preferred_id
            if (preferred_id and match_idx == 0)
            else f"call_{ep_short}_{turn_idx:03d}_{match_idx}"
        )
        calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": json.dumps(params, ensure_ascii=False),
                },
            }
        )
        spans.append(m.span())

    if not spans:
        return _sanitize_text(raw_content.strip()), []

    residual_parts: list[str] = []
    cursor = 0
    for start, end in spans:
        chunk = raw_content[cursor:start].strip()
        if chunk:
            residual_parts.append(chunk)
        cursor = end
    tail = raw_content[cursor:].strip()
    if tail:
        residual_parts.append(tail)
    residual = _sanitize_text("\n".join(residual_parts).strip())
    return residual, calls


def _strip_tool_response_wrapper(raw_content: str) -> str:
    m = TOOL_RESP_RE.match(raw_content)
    inner = m.group(1) if m else raw_content.strip()
    return _sanitize_text(inner, strip_think=True)


def _save_frame_bytes(
    raw_bytes: bytes,
    out_dir: Path,
    ep_uid: str,
    frame_idx: int,
    *,
    jpeg_quality: int = 88,
) -> str:
    """Persist an observation image under `frames/<ep_uid>/`, preferring compact JPEG."""
    frames_dir = out_dir / "frames" / ep_uid
    frames_dir.mkdir(parents=True, exist_ok=True)

    if _PILImage is not None:
        dst = frames_dir / f"{frame_idx:04d}.jpg"
        with _PILImage.open(io.BytesIO(raw_bytes)) as img:
            img.convert("RGB").save(dst, format="JPEG", quality=jpeg_quality, optimize=True)
        return dst.relative_to(out_dir).as_posix()

    if _FFMPEG_BIN and raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        dst = frames_dir / f"{frame_idx:04d}.jpg"
        proc = subprocess.run(
            [
                _FFMPEG_BIN,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "-i",
                "pipe:0",
                "-vframes",
                "1",
                "-q:v",
                "4",
                "-f",
                "image2",
                "-vcodec",
                "mjpeg",
                "pipe:1",
            ],
            input=raw_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.startswith(b"\xff\xd8"):
            dst.write_bytes(proc.stdout)
            return dst.relative_to(out_dir).as_posix()

    ext = ".jpg" if raw_bytes.startswith(b"\xff\xd8") else ".png"
    dst = frames_dir / f"{frame_idx:04d}{ext}"
    dst.write_bytes(raw_bytes)
    return dst.relative_to(out_dir).as_posix()


def _download_bytes(
    hf_relpath: str,
    *,
    revision: str,
    max_bytes: int | None = None,
    cache_dir: Path | None = None,
    retries: int = 5,
) -> bytes:
    """Download a file (or leading byte range) from Hugging Face with optional caching."""
    cache_key = hf_relpath if max_bytes is None else f"{hf_relpath}.first{max_bytes}"
    if cache_dir is not None:
        cached = cache_dir / cache_key
        if cached.exists() and cached.stat().st_size > 0:
            return cached.read_bytes()

    url = f"{_hf_endpoint()}/datasets/{HF_REPO_ID}/resolve/{revision}/{hf_relpath}"
    headers = {"User-Agent": "ShareRUA-ZDTaichu-Adapter/1.0"}
    if max_bytes is not None:
        headers["Range"] = f"bytes=0-{max_bytes - 1}"

    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = resp.read()
            if cache_dir is not None:
                cached = cache_dir / cache_key
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_bytes(data)
            return data
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            code = getattr(exc, "code", None)
            if code in (429, 500, 502, 503, 504) or code is None:
                if attempt < retries - 1:
                    time.sleep(2 ** (attempt + 1))
                    continue
            raise
    assert last_err is not None
    raise last_err


def _iter_tar_stream(
    fileobj: io.BufferedIOBase | io.BytesIO,
    *,
    allow_truncated: bool = False,
) -> Iterator[tuple[dict[str, Any], dict[str, bytes]]]:
    """Yield `(episode_dict, image_bytes_by_id)` sequentially from a WebDataset TAR stream."""
    try:
        with tarfile.open(fileobj=fileobj, mode="r|*") as archive:
            members = iter(archive)
            for member in members:
                if not member.isfile() or not member.name.endswith(".json"):
                    raise ValueError(f"Expected episode JSON member, found {member.name}")
                src = archive.extractfile(member)
                if src is None:
                    raise ValueError(f"Unreadable member {member.name}")
                episode = json.loads(src.read().decode("utf-8"))
                images: dict[str, bytes] = {}
                for img_meta in episode["images"]:
                    img_member = next(members, None)
                    if img_member is None or not img_member.isfile() or img_member.name != img_meta["file"]:
                        if allow_truncated:
                            return
                        raise ValueError(f"Missing or out-of-order image {img_meta['file']}")
                    img_src = archive.extractfile(img_member)
                    if img_src is None:
                        raise ValueError(f"Unreadable image member {img_member.name}")
                    img_bytes = img_src.read()
                    if len(img_bytes) != img_member.size:
                        if allow_truncated:
                            return
                        raise ValueError(f"Truncated image member {img_member.name}")
                    images[img_meta["image_id"]] = img_bytes
                yield episode, images
    except (tarfile.ReadError, EOFError, json.JSONDecodeError):
        if allow_truncated:
            return
        raise


def _iter_shard(
    shard_name: str,
    *,
    revision: str,
    source_dir: Path | None,
    offline: bool,
    cache_dir: Path | None,
    max_bytes: int | None = None,
) -> Iterator[tuple[dict[str, Any], dict[str, bytes]]]:
    relpath = f"{SHARD_SUBDIR}/{shard_name}"
    if source_dir is not None:
        local = source_dir / relpath
        if not local.exists():
            local = source_dir / shard_name
        if local.exists():
            with local.open("rb") as fh:
                yield from _iter_tar_stream(fh, allow_truncated=False)
            return
    if offline:
        raise FileNotFoundError(f"Offline mode enabled and local shard not found: {relpath}")

    raw = _download_bytes(relpath, revision=revision, max_bytes=max_bytes, cache_dir=cache_dir)
    yield from _iter_tar_stream(io.BytesIO(raw), allow_truncated=(max_bytes is not None))


def _text_with_image_blocks(
    raw_text: str,
    image_refs: list[str],
    image_bytes_by_id: dict[str, bytes],
    *,
    out_dir: Path,
    ep_uid: str,
    frame_counter: list[int],
) -> list[dict[str, Any]]:
    """Convert text containing `<|image|>` placeholders into ShareRUA multimodal blocks."""
    parts = raw_text.split(IMAGE_TOKEN)
    if len(parts) - 1 != len(image_refs):
        raise ValueError(
            f"Placeholder/image_ref mismatch in {ep_uid}: "
            f"{len(parts) - 1} tokens vs {len(image_refs)} refs"
        )
    blocks: list[dict[str, Any]] = []
    for idx, chunk in enumerate(parts):
        cleaned = _sanitize_text(chunk.strip(), strip_think=True)
        if cleaned:
            blocks.append({"type": "text", "text": cleaned})
        if idx < len(image_refs):
            ref = image_refs[idx]
            rel_img = _save_frame_bytes(image_bytes_by_id[ref], out_dir, ep_uid, frame_counter[0])
            frame_counter[0] += 1
            blocks.append({"type": "image", "image": rel_img})
    return blocks


def _convert_episode(
    episode: dict[str, Any],
    image_bytes_by_id: dict[str, bytes],
    *,
    shard_name: str,
    out_dir: Path,
) -> dict[str, Any]:
    traj_id = str(episode["trajectory_id"])
    ep_short = traj_id[:10]
    task_id = str(episode["task_id"])
    seed = int(episode["seed"])
    ep_uid = f"zdtaichu_robotwin_{task_id}_s{seed}_{ep_short}"

    src_msgs: list[dict[str, Any]] = episode["messages"]
    if not src_msgs or src_msgs[0].get("role") != "user":
        raise ValueError(f"{traj_id}: expected initial user message")

    out_messages: list[dict[str, Any]] = []
    supervise_indices: list[int] = []
    frame_counter = [0]

    # 1. Split M0 into `system` (instructions + RobotwinRobot API ref) and `user` (# Task card + 3 step-0 frames).
    m0_content = str(src_msgs[0].get("content") or "")
    m0_refs = list(src_msgs[0].get("image_refs") or [])
    split_marker = "\n# Task card\n"
    if split_marker in m0_content:
        sys_text, task_card_tail = m0_content.split(split_marker, 1)
        user0_text = "# Task card\n" + task_card_tail
    else:
        sys_text = (
            "You control a dual-arm ALOHA-AgileX robot in RoboTwin 2.0 via the persistent "
            "Python notebook tool `python(code)` and terminate with `finish(status, summary)`."
        )
        user0_text = m0_content

    out_messages.append({"role": "system", "content": _sanitize_text(sys_text.strip(), strip_think=True)})
    user0_blocks = _text_with_image_blocks(
        user0_text,
        m0_refs,
        image_bytes_by_id,
        out_dir=out_dir,
        ep_uid=ep_uid,
        frame_counter=frame_counter,
    )
    out_messages.append({"role": "user", "content": user0_blocks})

    # 2. Walk remaining turns, pairing assistant tool calls with tool receipts and merging
    #    follow-up "Images returned by tool call <id>..." user messages into the tool receipt.
    used_call_ids: set[str] = set()
    pending_calls: list[tuple[str, str]] = []
    asst_turn_num = 0
    idx = 1
    while idx < len(src_msgs):
        msg = src_msgs[idx]
        role = str(msg.get("role") or "")
        content = str(msg.get("content") or "")
        refs = list(msg.get("image_refs") or [])

        if role == "assistant":
            asst_turn_num += 1
            # Peek ahead to reuse upstream chatcmpl-tool-* ID if an image return follows the tool response.
            preferred_id: str | None = None
            if (
                idx + 2 < len(src_msgs)
                and src_msgs[idx + 1].get("role") == "tool"
                and src_msgs[idx + 2].get("role") == "user"
            ):
                m_img = TOOL_IMG_USER_RE.match(str(src_msgs[idx + 2].get("content") or ""))
                if m_img:
                    cand_id = m_img.group(1)
                    if cand_id not in used_call_ids:
                        preferred_id = cand_id

            residual, tool_calls = _parse_tool_calls(
                content, ep_short, asst_turn_num, preferred_id=preferred_id
            )
            for tc in tool_calls:
                cid = tc["id"]
                while cid in used_call_ids:
                    cid = f"{cid}_{asst_turn_num}"
                tc["id"] = cid
                used_call_ids.add(cid)
                pending_calls.append((cid, tc["function"]["name"]))

            out_msg: dict[str, Any] = {"role": "assistant", "content": residual}
            reasoning = msg.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning.strip():
                out_msg["reasoning_content"] = _sanitize_text(reasoning.strip())
            if tool_calls:
                out_msg["tool_calls"] = tool_calls

            out_idx = len(out_messages)
            out_messages.append(out_msg)
            if int(msg.get("train") or 0) == 1:
                supervise_indices.append(out_idx)
            idx += 1

        elif role == "tool":
            if pending_calls:
                call_id, fn_name = pending_calls.pop(0)
            else:
                call_id = f"call_{ep_short}_orphan_{idx}"
                fn_name = "python"

            tool_text = _strip_tool_response_wrapper(content)
            blocks: list[dict[str, Any]] = []
            if refs:
                blocks.extend(
                    _text_with_image_blocks(
                        tool_text,
                        refs,
                        image_bytes_by_id,
                        out_dir=out_dir,
                        ep_uid=ep_uid,
                        frame_counter=frame_counter,
                    )
                )
            elif tool_text:
                blocks.append({"type": "text", "text": tool_text})

            # Merge an immediately following tool-image wrapper user message into this tool message.
            if idx + 1 < len(src_msgs) and src_msgs[idx + 1].get("role") == "user":
                nxt = src_msgs[idx + 1]
                nxt_content = str(nxt.get("content") or "")
                nxt_refs = list(nxt.get("image_refs") or [])
                if TOOL_IMG_USER_RE.match(nxt_content):
                    blocks.extend(
                        _text_with_image_blocks(
                            nxt_content,
                            nxt_refs,
                            image_bytes_by_id,
                            out_dir=out_dir,
                            ep_uid=ep_uid,
                            frame_counter=frame_counter,
                        )
                    )
                    idx += 1

            has_img = any(b.get("type") == "image" for b in blocks)
            tool_content: str | list[dict[str, Any]]
            if has_img:
                tool_content = blocks
            elif blocks:
                tool_content = "\n".join(str(b.get("text") or "") for b in blocks)
            else:
                tool_content = "(empty tool output)"

            out_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": fn_name,
                    "content": tool_content,
                }
            )
            idx += 1

        elif role == "user":
            if refs:
                u_blocks = _text_with_image_blocks(
                    content,
                    refs,
                    image_bytes_by_id,
                    out_dir=out_dir,
                    ep_uid=ep_uid,
                    frame_counter=frame_counter,
                )
                out_messages.append({"role": "user", "content": u_blocks})
            else:
                out_messages.append(
                    {"role": "user", "content": _sanitize_text(content.strip(), strip_think=True)}
                )
            idx += 1

        else:
            idx += 1

    # Ensure episode terminates cleanly after a supervised or final assistant/tool exchange.
    if not supervise_indices:
        supervise_indices = [i for i, m in enumerate(out_messages) if m["role"] == "assistant"]

    return {
        "uid": ep_uid,
        "tools": TOOLS_SCHEMA,
        "messages": out_messages,
        "supervise": supervise_indices,
        "meta": {
            "benchmark": "robotwin",
            "suite_or_task": task_id,
            "task": task_id,
            "instruction": str(episode.get("instruction") or ""),
            "split": "train",
            "variant": str(episode.get("suite") or "demo_randomized"),
            "seed": seed,
            "layout_id": f"{task_id}__seed{seed}",
            "outcome_tier": "success_complete" if episode.get("environment_success") else "goal_directed_partial",
            "success": bool(episode.get("environment_success")),
            "termination_reason": str(episode.get("termination_reason") or "completed"),
            "vla_enabled": bool(episode.get("vla_enabled")),
            "source_repo": HF_REPO_ID,
            "source_revision": HF_REVISION,
            "source_shard": f"{SHARD_SUBDIR}/{shard_name}",
            "source_trajectory_id": traj_id,
            "num_turns": asst_turn_num,
            "num_supervised_turns": len(supervise_indices),
            "num_images": frame_counter[0],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert TaichuAI/ZDTaichu5.1-RUA-SFT RoboTwin success TAR shards to ShareRUA."
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory for rollouts.jsonl and frames/.")
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of diverse episodes to export in sample mode (default: 5; ignored when --all is set).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Export all 3,000 verified successful episodes across all 10 RoboTwin success TAR shards.",
    )
    parser.add_argument(
        "--max-sample-turns",
        type=int,
        default=50,
        help="In sample mode (without --all), prefer episodes with <= this many assistant turns (default: 50).",
    )
    parser.add_argument("--revision", type=str, default=HF_REVISION, help="Pinned Hugging Face commit SHA.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Optional local snapshot root containing data/robotwin/success/train-*.tar.",
    )
    parser.add_argument("--offline", action="store_true", help="Read only from --source-dir without network access.")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional directory to cache downloaded TAR shards / prefixes.",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    converted: list[dict[str, Any]] = []

    if args.all:
        for shard_name in SHARD_NAMES:
            for ep, img_map in _iter_shard(
                shard_name,
                revision=args.revision,
                source_dir=args.source_dir,
                offline=args.offline,
                cache_dir=args.cache_dir,
                max_bytes=None,
            ):
                if not ep.get("environment_success"):
                    continue
                converted.append(_convert_episode(ep, img_map, shard_name=shard_name, out_dir=args.out))
    else:
        seen_tasks: set[str] = set()
        remaining = max(1, args.limit)
        # Use compact shard prefixes when grabbing the default diverse 5-task sample.
        shard_plan: list[tuple[str, int | None, int]] = (
            DEFAULT_SAMPLE_SHARDS
            if args.limit <= 5
            else [(name, None, remaining) for name in SHARD_NAMES]
        )
        for shard_name, max_bytes, shard_quota in shard_plan:
            if remaining <= 0:
                break
            taken = 0
            for ep, img_map in _iter_shard(
                shard_name,
                revision=args.revision,
                source_dir=args.source_dir,
                offline=args.offline,
                cache_dir=args.cache_dir,
                max_bytes=max_bytes,
            ):
                if not ep.get("environment_success"):
                    continue
                task_id = str(ep["task_id"])
                if task_id in seen_tasks:
                    continue
                n_asst = sum(1 for m in ep["messages"] if m.get("role") == "assistant")
                if n_asst > args.max_sample_turns:
                    continue
                converted.append(_convert_episode(ep, img_map, shard_name=shard_name, out_dir=args.out))
                seen_tasks.add(task_id)
                taken += 1
                remaining -= 1
                if taken >= shard_quota or remaining <= 0:
                    break

    if not converted:
        raise RuntimeError("No episodes were converted.")

    rollouts_path = args.out / "rollouts.jsonl"
    with rollouts_path.open("w", encoding="utf-8") as fh:
        for rec in converted:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    script_dir = Path(__file__).resolve().parent
    for fname in ("contract.json", "submission.json"):
        src = script_dir / fname
        dst = args.out / fname
        if src.exists() and src.resolve() != dst.resolve():
            shutil.copy2(src, dst)

    total_turns = sum(r["meta"]["num_turns"] for r in converted)
    sup_turns = sum(r["meta"]["num_supervised_turns"] for r in converted)
    total_imgs = sum(r["meta"]["num_images"] for r in converted)
    print(
        f"Converted {len(converted)} episodes "
        f"({total_turns} assistant turns, {sup_turns} supervised, {total_imgs} images) "
        f"into {rollouts_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
