#!/usr/bin/env python3
"""Kinex HandsOn Transfer-16 Dexterous Coding-Agent Traces | ShareRUA Custom + Adapter | MIT

Author: Junhao Chen <yisuanwang@gmail.com> (SIGS, Tsinghua University)
Original dataset: stacx-lab/kinex-handson-traces (MIT license)
    https://huggingface.co/datasets/stacx-lab/kinex-handson-traces

Key fidelity properties:
    - Reads the upstream evaluation index `site/results.json` and filters strictly to
      verified successful episodes (`success == True`) across all 4 Kinex runs
      (`basic-astra63-xhigh`, `v14-astra63-xhigh`, `basic-astra63-medium`, `v8-astra63-medium`).
    - Converts each episode's `detail/transcript.json` into OpenAI-compatible multi-turn
      `messages` + top-level `tools` schema, preserving native assistant `reasoning` summaries
      in `reasoning_content`, structured `tool_calls`, paired `role: "tool"` receipts, and
      SHA256-verified 854x480 RGB camera observations (`observations/*.png`).
    - Keeps unsuccessful tool calls visible in context while masking error turns out of
      `supervise` so downstream fine-tuning only supervises valid tool executions.
    - Sanitizes any host-local path patterns without altering robot coordinates or code logic.
    - Works with Python standard library only (optionally using Pillow or ffmpeg for compact
      JPEG frame encoding and `huggingface_hub` if installed; respects `HF_ENDPOINT`).

Usage:
    # Fast 4-episode sample spanning 3 HandsOn tasks and basic/v14 configs:
    python3 converter.py --out ./out --limit 4

    # Full 83-episode conversion across all 4 Kinex runs:
    python3 converter.py --out ./out --all

    # Offline conversion from a local snapshot of stacx-lab/kinex-handson-traces:
    python3 converter.py --out ./out --source-dir /path/to/local_repo --offline --all

Security note: Never execute recorded Python or shell tool calls from the dataset.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any
import urllib.error
import urllib.request

HF_DATASET_ID = "stacx-lab/kinex-handson-traces"
PINNED_REVISION = "2e1864d8e20bde5522262f316eb43e3aaf0688d0"
DEFAULT_MAX_PER_LAYOUT = 10

HOST_PATH_SANITIZE_RE = re.compile(
    r"(?:/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|/root/[A-Za-z0-9._-]+/"
    r"|C:\\Users\\[A-Za-z0-9._-]+\\|/data/[A-Za-z0-9._-]+/(?:episodes|workspace|runs|datasets)/"
    r"|/mnt/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+/)"
)
DOT_AGENT_DIR_RE = re.compile(r"(^|[\s\"'(=/])\.(codex|claude|agents)/")
THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)

# Diverse verified sample spanning 3 HandsOn tasks and both `basic` and `v14` configs (all <=50 turns)
DEFAULT_SAMPLE_FOLDERS = (
    "handson/basic/gpt-6.3-astra/xhigh/11-gen02-open-trash-bin/seed1",
    "handson/basic/gpt-6.3-astra/xhigh/12-gen03-orient-bottle-upright/seed0",
    "handson/basic/gpt-6.3-astra/xhigh/16-gen07-stack-boxes/seed6",
    "handson/v14/gpt-6.3-astra/xhigh/11-gen02-open-trash-bin/seed0",
)

_FFMPEG_BIN = shutil.which("ffmpeg")
try:
    from PIL import Image as _PILImage  # type: ignore
except ImportError:
    _PILImage = None


def _hf_endpoint() -> str:
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def _sanitize_text(text: str, *, is_observation: bool = False) -> str:
    """Sanitize host paths / hidden agent dirs (and strip stray <think> tags from tool outputs)."""
    cleaned = HOST_PATH_SANITIZE_RE.sub("./", text)
    cleaned = DOT_AGENT_DIR_RE.sub(r"\1workspace_\2/", cleaned)
    if is_observation:
        cleaned = THINK_TAG_RE.sub("[think]", cleaned)
    return cleaned


def _fetch_hf_file(
    rel_path: str,
    *,
    revision: str,
    source_dir: Path | None,
    offline: bool,
    cache_dir: Path | None = None,
    retries: int = 5,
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
        dest = (cache_dir or Path("/tmp/kinex_handson_cache")) / revision / rel_path
        if dest.exists() and dest.stat().st_size > 0:
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"{_hf_endpoint()}/datasets/{HF_DATASET_ID}/resolve/{revision}/{rel_path}"
        last_err: Exception | None = None
        for attempt in range(retries):
            req = urllib.request.Request(url, headers={"User-Agent": "sharerua-adapter/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = resp.read()
                dest.write_bytes(data)
                return dest
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
                last_err = exc
                code = getattr(exc, "code", None)
                if code in (429, 500, 502, 503, 504) or code is None:
                    if attempt < retries - 1:
                        time.sleep(1.5 * (2**attempt))
                        continue
                raise
        assert last_err is not None
        raise last_err


def _save_observation_frame(
    src_path: Path,
    out_dir: Path,
    ep_uid: str,
    obs_idx: int,
    *,
    expected_sha256: str | None = None,
    jpeg_quality: int = 86,
) -> str:
    """Verify upstream PNG integrity and save an RGB JPEG (or verified PNG fallback) under frames/."""
    raw_bytes = src_path.read_bytes()
    if expected_sha256:
        actual = hashlib.sha256(raw_bytes).hexdigest()
        if actual != expected_sha256:
            raise ValueError(
                f"SHA256 mismatch for {src_path}: expected {expected_sha256}, got {actual}"
            )

    frames_dir = out_dir / "frames" / ep_uid
    frames_dir.mkdir(parents=True, exist_ok=True)

    if _PILImage is not None:
        rel_path = f"frames/{ep_uid}/obs_{obs_idx:03d}.jpg"
        dest = out_dir / rel_path
        with _PILImage.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            im.convert("RGB").save(dest, format="JPEG", quality=jpeg_quality, optimize=True)
        return rel_path

    if _FFMPEG_BIN and raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        rel_path = f"frames/{ep_uid}/obs_{obs_idx:03d}.jpg"
        dest = out_dir / rel_path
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
                "6",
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
            dest.write_bytes(proc.stdout)
            return rel_path

    ext = ".jpg" if raw_bytes.startswith(b"\xff\xd8") else ".png"
    rel_path = f"frames/{ep_uid}/obs_{obs_idx:03d}{ext}"
    (out_dir / rel_path).write_bytes(raw_bytes)
    return rel_path


def _extract_system_and_tools(sys_msg: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Extract readable system prompt text and OpenAI-style function tool schemas."""
    sys_chunks: list[str] = []
    tools_schema: list[dict[str, Any]] = []
    for part in sys_msg.get("parts") or []:
        if not isinstance(part, dict):
            continue
        label = str(part.get("label") or "")
        text = str(part.get("text") or "").strip()
        if not text:
            continue
        if label == "Registered tools":
            try:
                raw_tools = json.loads(text)
            except json.JSONDecodeError:
                raw_tools = []
            if isinstance(raw_tools, list):
                for tool in raw_tools:
                    if not isinstance(tool, dict) or not tool.get("name"):
                        continue
                    tools_schema.append(
                        {
                            "type": "function",
                            "function": {
                                "name": str(tool["name"]),
                                "description": _sanitize_text(str(tool.get("description") or "")),
                                "parameters": tool.get("parameters")
                                if isinstance(tool.get("parameters"), dict)
                                else {"type": "object", "properties": {}},
                            },
                        }
                    )
        elif label == "System prompt sections":
            try:
                sections = json.loads(text)
            except json.JSONDecodeError:
                sections = None
            if isinstance(sections, dict):
                for sec_key, sec_val in sections.items():
                    if sec_key in {"cwd", "skills"}:
                        continue
                    val_str = str(sec_val or "").strip()
                    if val_str:
                        sys_chunks.append(_sanitize_text(val_str))
            else:
                sys_chunks.append(_sanitize_text(text))
        else:
            sys_chunks.append(_sanitize_text(text))

    system_text = "\n\n".join(sys_chunks).strip()
    if not system_text:
        system_text = (
            "You are a Kinex coding agent controlling dual 7-DoF ROKAE AR5 arms with "
            "20-DoF Wuji dexterous hands in Isaac Sim 5.1 (HandsOn Transfer-16) via registered tools."
        )
    return system_text, tools_schema


def _build_tool_result_content(
    tr_msg: dict[str, Any],
    *,
    ep_folder: str,
    ep_uid: str,
    out_dir: Path,
    img_counter: list[int],
    revision: str,
    source_dir: Path | None,
    offline: bool,
    cache_dir: Path | None,
) -> str | list[dict[str, Any]]:
    """Build text or multimodal content blocks for one `role: "tool"` message."""
    blocks: list[dict[str, Any]] = []
    has_image = False

    for part in tr_msg.get("parts") or []:
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype == "text":
            text = _sanitize_text(str(part.get("text") or "").strip(), is_observation=True)
            if text:
                blocks.append({"type": "text", "text": text})
        elif ptype == "image":
            src_rel = str(part.get("src") or "").strip()
            if not src_rel:
                continue
            hf_rel = f"{ep_folder}/detail/{src_rel}"
            img_src = _fetch_hf_file(
                hf_rel,
                revision=revision,
                source_dir=source_dir,
                offline=offline,
                cache_dir=cache_dir,
            )
            saved_rel = _save_observation_frame(
                img_src,
                out_dir,
                ep_uid,
                img_counter[0],
                expected_sha256=part.get("source_sha256"),
            )
            img_counter[0] += 1
            blocks.append({"type": "image", "image": saved_rel})
            has_image = True

    if not blocks:
        return "(empty tool output)"
    if not has_image:
        return "\n".join(b["text"] for b in blocks if b.get("type") == "text")
    return blocks


def _convert_episode(
    ep_entry: dict[str, Any],
    *,
    out_dir: Path,
    revision: str,
    source_dir: Path | None,
    offline: bool,
    cache_dir: Path | None,
) -> dict[str, Any]:
    """Convert one Kinex HandsOn Transfer-16 episode into a ShareRUA rollout record."""
    ep_folder = str(ep_entry["folder"]).strip("/")
    run_id = str(ep_entry["run"])
    task = str(ep_entry["task"])
    family = str(ep_entry.get("family") or "gen")
    candidate = int(ep_entry.get("candidate", 0))
    ep_uid = f"{run_id}__{task}__cand{candidate}"
    layout_id = f"handson/{task}/candidate_{candidate}"

    tr_path = _fetch_hf_file(
        f"{ep_folder}/detail/transcript.json",
        revision=revision,
        source_dir=source_dir,
        offline=offline,
        cache_dir=cache_dir,
    )
    verdict_path = _fetch_hf_file(
        f"{ep_folder}/detail/verdict.json",
        revision=revision,
        source_dir=source_dir,
        offline=offline,
        cache_dir=cache_dir,
    )
    transcript = json.loads(tr_path.read_text(encoding="utf-8"))
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    raw_msgs = transcript.get("messages") or []

    tool_results_by_call_id: dict[str, dict[str, Any]] = {}
    for m in raw_msgs:
        if m.get("role") == "toolResult" and m.get("toolCallId"):
            tool_results_by_call_id[str(m["toolCallId"])] = m

    system_text = ""
    tools_schema: list[dict[str, Any]] = []
    initial_user_chunks: list[str] = []
    out_messages: list[dict[str, Any]] = []
    supervise_indices: list[int] = []
    img_counter = [0]
    used_call_ids: set[str] = set()
    declared_tool_names: set[str] = set()
    seen_first_assistant = False
    instruction_text = str(ep_entry.get("instruction") or "").strip()

    for m in raw_msgs:
        role = m.get("role")
        parts = m.get("parts") or []

        if role == "system" and not system_text:
            system_text, tools_schema = _extract_system_and_tools(m)
            declared_tool_names = {t["function"]["name"] for t in tools_schema}
            continue

        if role == "context" and not seen_first_assistant:
            if m.get("source_type") == "custom_message":
                for p in parts:
                    if isinstance(p, dict) and p.get("type") == "text":
                        txt = _sanitize_text(str(p.get("text") or "").strip(), is_observation=True)
                        if txt.startswith("<kinex_context>"):
                            initial_user_chunks.append(txt)
            continue

        if role == "user":
            u_texts = [
                _sanitize_text(str(p.get("text") or "").strip(), is_observation=True)
                for p in parts
                if isinstance(p, dict) and p.get("type") == "text" and str(p.get("text") or "").strip()
            ]
            if not u_texts:
                continue
            if not seen_first_assistant:
                if not instruction_text:
                    instruction_text = u_texts[0].splitlines()[0].strip()
                initial_user_chunks.extend(u_texts)
            else:
                out_messages.append({"role": "user", "content": "\n\n".join(u_texts)})
            continue

        if role == "assistant":
            if not seen_first_assistant:
                seen_first_assistant = True
                out_messages.append({"role": "system", "content": system_text})
                user_prompt = "\n\n".join(initial_user_chunks).strip()
                if not user_prompt:
                    user_prompt = f"Complete HandsOn Transfer-16 task: {task}"
                out_messages.append({"role": "user", "content": user_prompt})

            reasoning_parts: list[str] = []
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            paired_results: list[tuple[str, str, dict[str, Any] | None]] = []
            turn_has_error = False

            for p in parts:
                if not isinstance(p, dict):
                    continue
                ptype = p.get("type")
                if ptype in {"reasoning", "thinking"}:
                    rtxt = _sanitize_text(str(p.get("text") or "").strip())
                    if rtxt:
                        reasoning_parts.append(rtxt)
                elif ptype == "text":
                    ttxt = _sanitize_text(str(p.get("text") or "").strip())
                    if ttxt:
                        text_parts.append(ttxt)
                elif ptype in {"tool", "toolCall"}:
                    raw_cid = str(p.get("callID") or p.get("id") or "").strip()
                    tname = str(p.get("name") or "").strip()
                    if not raw_cid or not tname:
                        continue
                    cid = raw_cid
                    suffix = 1
                    while cid in used_call_ids:
                        cid = f"{raw_cid}_{suffix}"
                        suffix += 1
                    used_call_ids.add(cid)

                    if declared_tool_names and tname not in declared_tool_names:
                        tools_schema.append(
                            {
                                "type": "function",
                                "function": {
                                    "name": tname,
                                    "description": f"Kinex runtime tool `{tname}`.",
                                    "parameters": {"type": "object", "properties": {}},
                                },
                            }
                        )
                        declared_tool_names.add(tname)

                    raw_input = p.get("input") if "input" in p else p.get("arguments")
                    args_str = _sanitize_text(
                        json.dumps(raw_input if raw_input is not None else {}, ensure_ascii=False)
                    )
                    tool_calls.append(
                        {
                            "id": cid,
                            "type": "function",
                            "function": {"name": tname, "arguments": args_str},
                        }
                    )
                    tr_match = tool_results_by_call_id.get(raw_cid)
                    if bool(p.get("isError")) or (
                        tr_match and (bool(tr_match.get("error")) or bool(tr_match.get("isError")))
                    ):
                        turn_has_error = True
                    paired_results.append((cid, tname, tr_match))

            if not text_parts and not tool_calls:
                continue

            asst_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "\n\n".join(text_parts),
            }
            if reasoning_parts:
                asst_msg["reasoning_content"] = "\n\n".join(reasoning_parts)
            if tool_calls:
                asst_msg["tool_calls"] = tool_calls

            asst_idx = len(out_messages)
            out_messages.append(asst_msg)
            if not turn_has_error:
                supervise_indices.append(asst_idx)

            for cid, tname, tr_match in paired_results:
                if tr_match is not None:
                    tr_content = _build_tool_result_content(
                        tr_match,
                        ep_folder=ep_folder,
                        ep_uid=ep_uid,
                        out_dir=out_dir,
                        img_counter=img_counter,
                        revision=revision,
                        source_dir=source_dir,
                        offline=offline,
                        cache_dir=cache_dir,
                    )
                else:
                    tr_content = "(tool execution completed with no recorded output)"
                out_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": cid,
                        "name": tname,
                        "content": tr_content,
                    }
                )

    if not supervise_indices:
        asst_idxs = [i for i, msg in enumerate(out_messages) if msg.get("role") == "assistant"]
        if asst_idxs:
            supervise_indices = [asst_idxs[-1]]

    return {
        "uid": ep_uid,
        "tools": tools_schema,
        "messages": out_messages,
        "supervise": supervise_indices,
        "meta": {
            "benchmark": "custom_handson_transfer16",
            "suite_or_task": task,
            "task": str(verdict.get("native_task") or task),
            "task_family": family,
            "instruction": instruction_text,
            "layout_id": layout_id,
            "candidate": candidate,
            "native_seed": int(
                (verdict.get("initialization") or {}).get("native_seed")
                or ep_entry.get("native_seed")
                or 0
            ),
            "split": "eval",
            "run_id": run_id,
            "config_group": str(ep_entry.get("config_group") or ""),
            "outcome_tier": "success_complete" if verdict.get("success", True) else "goal_directed_partial",
            "success": bool(verdict.get("success", ep_entry.get("success", True))),
            "native_reward": float(verdict.get("native_reward", ep_entry.get("native_reward", 1.0))),
            "sim_steps": int(verdict.get("steps", ep_entry.get("steps", 0))),
            "source_folder": ep_folder,
            "source_dataset": HF_DATASET_ID,
            "source_revision": revision,
            "num_images": img_counter[0],
            "num_supervised_turns": len(supervise_indices),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert stacx-lab/kinex-handson-traces into ShareRUA Chat-JSON format."
    )
    parser.add_argument("--out", type=Path, required=True, help="Output staging directory")
    parser.add_argument(
        "--limit",
        type=int,
        default=4,
        help="Maximum episodes to convert in sample mode (default: 4; ignored with --all)",
    )
    parser.add_argument("--all", action="store_true", help="Convert all 83 successful HandsOn episodes")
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
    results_path = _fetch_hf_file(
        "site/results.json",
        revision=args.revision,
        source_dir=args.source_dir,
        offline=args.offline,
        cache_dir=args.cache_dir,
    )
    results_index = json.loads(results_path.read_text(encoding="utf-8"))
    kinex_success = [ep for ep in results_index.get("episodes") or [] if ep.get("success")]

    if args.all:
        selected = kinex_success
    else:
        by_folder = {str(ep["folder"]).strip("/"): ep for ep in kinex_success}
        preferred = [by_folder[f] for f in DEFAULT_SAMPLE_FOLDERS if f in by_folder]
        pref_set = {str(ep["folder"]).strip("/") for ep in preferred}
        rest = [ep for ep in kinex_success if str(ep["folder"]).strip("/") not in pref_set]
        selected = (preferred + rest)[: max(1, args.limit)]

    layout_counts: Counter[str] = Counter()
    converted: list[dict[str, Any]] = []
    for ep in selected:
        layout_id = f"handson/{ep['task']}/candidate_{int(ep.get('candidate', 0))}"
        if layout_counts[layout_id] >= args.max_per_layout:
            continue
        rec = _convert_episode(
            ep,
            out_dir=args.out,
            revision=args.revision,
            source_dir=args.source_dir,
            offline=args.offline,
            cache_dir=args.cache_dir,
        )
        layout_counts[layout_id] += 1
        converted.append(rec)

    rollouts_path = args.out / "rollouts.jsonl"
    with rollouts_path.open("w", encoding="utf-8") as out_fh:
        for rec in converted:
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    script_dir = Path(__file__).resolve().parent
    for fname in ("contract.json", "submission.json"):
        src = script_dir / fname
        dst = args.out / fname
        if src.exists() and src.resolve() != dst.resolve():
            shutil.copy2(src, dst)

    turns = sum(rec["meta"]["num_supervised_turns"] for rec in converted)
    imgs = sum(rec["meta"]["num_images"] for rec in converted)
    print(f"Converted {len(converted)} episodes ({turns} supervised turns, {imgs} images) into {rollouts_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
