"""Kinex RoboDojo Coding-Agent Traces | ShareRUA Custom + Adapter | MIT

Original dataset: stacx-lab/kinex-robodojo-traces (MIT license)
    https://huggingface.co/datasets/stacx-lab/kinex-robodojo-traces
ShareRUA adapter and physical contract alignment: Junhao Chen (SIGS, Tsinghua University).

Converts the 702 verified successful closed-loop Kinex basic coding-agent evaluation
episodes across all 10 Kinex runs and 42 RoboDojo tasks from `stacx-lab/kinex-robodojo-traces`
into ShareRUA Unified Superset Chat-JSON (`rollouts.jsonl` + `frames/`).

Key fidelity properties:
    - Reads the upstream index `site/results.json` and filters strictly to Kinex basic runs
      (`not run.startswith("codex-")`) that passed RoboDojo's native verdict (`success == True`).
    - Converts each episode's `detail/transcript.json` into OpenAI-compatible multi-turn
      `messages` + top-level `tools` schema, preserving assistant `reasoning` summaries in
      `reasoning_content`, structured `tool_calls`, paired `role: "tool"` receipts, and
      640x480 RGB camera observations (`observations/*.png` verified & saved as RGB JPEGs).
    - Keeps unsuccessful tool attempts visible in context while excluding error turns from
      `supervise` so downstream SFT only supervises valid tool executions.
    - Sanitizes any host-local path patterns without altering robot coordinates or code logic.

Dependencies (Python 3.10+):
    pip install Pillow huggingface_hub

Usage:
    # Fast 4-episode sample spanning 4 distinct RoboDojo tasks and 3 Kinex runs:
    python3 converter.py --out workspace/kinex-robodojo-traces-adapter/staging --limit 4

    # Full 702-episode conversion across all 10 Kinex basic runs:
    python3 converter.py --out /path/to/full_out --all

    # Offline conversion from a local snapshot of stacx-lab/kinex-robodojo-traces:
    python3 converter.py --out /path/to/out --source-dir /path/to/local_repo --offline --all

Security note: Never execute recorded Python or shell tool calls from the dataset.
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
import urllib.request

from PIL import Image

HF_DATASET_ID = "stacx-lab/kinex-robodojo-traces"
PINNED_REVISION = "a8dea5d5dce46ccb5e701c26b1cd20633820ea34"
DEFAULT_MAX_PER_LAYOUT = 10

HOST_PATH_SANITIZE_RE = re.compile(
    r"(?:/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|/root/[A-Za-z0-9._-]+/"
    r"|C:\\Users\\[A-Za-z0-9._-]+\\|/data/[A-Za-z0-9._-]+/(?:episodes|workspace|runs|datasets)/"
    r"|/mnt/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+/)"
)
DOT_AGENT_DIR_RE = re.compile(r"(^|[\s\"'(=/])\.(codex|claude|agents)/")
THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)

# Compact diverse sample across 4 RoboDojo tasks and 3 Kinex runs
DEFAULT_SAMPLE_FOLDERS = (
    "robodojo/basic/gpt-6.2-astra/xhigh/20-general-pickup/standard-layout8",
    "robodojo/basic/gpt-6.2-astra/xhigh/11-align-blocks/standard-layout2",
    "robodojo/basic-minimal/gpt-6.3-astra/medium/27-match-and-pick-from-conveyor/standard-layout1",
    "robodojo/basic-full/gpt-6.3-astra/medium/38-press-by-number/standard-layout0",
)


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
        dest = (cache_dir or Path("/tmp/kinex_robodojo_cache")) / revision / rel_path
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/{HF_DATASET_ID}/resolve/{revision}/{rel_path}"
            req = urllib.request.Request(url, headers={"User-Agent": "sharerua-adapter/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as fh:
                shutil.copyfileobj(resp, fh)
        return dest


def _save_observation_frame(
    src_path: Path,
    out_dir: Path,
    ep_uid: str,
    obs_idx: int,
    *,
    expected_sha256: str | None = None,
    jpeg_quality: int = 90,
) -> str:
    """Verify upstream PNG integrity and save an RGB JPEG under frames/<ep_uid>/."""
    raw_bytes = src_path.read_bytes()
    if expected_sha256:
        actual = hashlib.sha256(raw_bytes).hexdigest()
        if actual != expected_sha256:
            raise ValueError(
                f"SHA256 mismatch for {src_path}: expected {expected_sha256}, got {actual}"
            )
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im.load()
        rgb = im.convert("RGB")
        rel_path = f"frames/{ep_uid}/obs_{obs_idx:03d}.jpg"
        dest = out_dir / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            dest.unlink()
        rgb.save(dest, format="JPEG", quality=jpeg_quality, optimize=True)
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
            "You are a Kinex coding agent controlling a dual-arm ARX-X5 robot in RoboDojo "
            "via registered tools (`exec`, `read`, `write`, `edit`, `bash`, `lib`, `grep`, `find`, `ls`)."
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
    """Convert one Kinex RoboDojo episode into a ShareRUA rollout record."""
    ep_folder = str(ep_entry["folder"]).strip("/")
    run_id = str(ep_entry["run"])
    task = str(ep_entry["task"])
    variant = str(ep_entry.get("variant") or "standard")
    layout_num = int(ep_entry.get("layout", 0))
    ep_uid = f"{run_id}__{task}__{variant}-layout{layout_num}"
    layout_id = f"robodojo/{task}/{variant}_layout_{layout_num}"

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

    # Index all toolResult messages by toolCallId for strict deterministic pairing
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
    instruction_text = ""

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
                    user_prompt = f"Complete RoboDojo task: {task}"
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
                if ptype == "reasoning":
                    rtxt = _sanitize_text(str(p.get("text") or "").strip())
                    if rtxt:
                        reasoning_parts.append(rtxt)
                elif ptype == "text":
                    ttxt = _sanitize_text(str(p.get("text") or "").strip())
                    if ttxt:
                        text_parts.append(ttxt)
                elif ptype == "tool":
                    raw_cid = str(p.get("callID") or "").strip()
                    tname = str(p.get("name") or "").strip()
                    if not raw_cid or not tname:
                        continue
                    # Guarantee globally unique tool_call_id within the episode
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

                    raw_input = p.get("input")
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
                    if bool(p.get("isError")) or (tr_match and bool(tr_match.get("error"))):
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
        # Fallback if every turn had a transient tool error: supervise final valid assistant turn
        asst_idxs = [i for i, msg in enumerate(out_messages) if msg.get("role") == "assistant"]
        if asst_idxs:
            supervise_indices = [asst_idxs[-1]]

    return {
        "uid": ep_uid,
        "tools": tools_schema,
        "messages": out_messages,
        "supervise": supervise_indices,
        "meta": {
            "benchmark": "robodojo",
            "task": str(verdict.get("native_task") or task),
            "task_slug": task,
            "instruction": instruction_text,
            "layout_id": layout_id,
            "layout_file": str(ep_entry.get("layout_file") or ""),
            "variant": variant,
            "layout_index": layout_num,
            "split": "eval",
            "run_id": run_id,
            "success": bool(verdict.get("success", ep_entry.get("success", True))),
            "native_score": float(verdict.get("score", ep_entry.get("score", 100.0))),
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
        description="Convert stacx-lab/kinex-robodojo-traces into ShareRUA Chat-JSON format."
    )
    parser.add_argument("--out", type=Path, required=True, help="Output staging directory")
    parser.add_argument(
        "--limit",
        type=int,
        default=4,
        help="Maximum episodes to convert in sample mode (default: 4; ignored with --all)",
    )
    parser.add_argument("--all", action="store_true", help="Convert all 702 successful Kinex basic episodes")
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
    kinex_success = [
        ep
        for ep in results_index.get("episodes") or []
        if ep.get("success") and not str(ep.get("run") or "").startswith("codex-")
    ]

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
        layout_id = f"robodojo/{ep['task']}/{ep.get('variant', 'standard')}_layout_{int(ep.get('layout', 0))}"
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
        if src.exists():
            shutil.copy2(src, dst)

    turns = sum(rec["meta"]["num_supervised_turns"] for rec in converted)
    imgs = sum(rec["meta"]["num_images"] for rec in converted)
    print(f"Converted {len(converted)} episodes ({turns} supervised turns, {imgs} images) into {rollouts_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
