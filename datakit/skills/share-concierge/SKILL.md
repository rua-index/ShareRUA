---
name: share-concierge
description: Default contributor mode. A guided onboarding concierge that walks a contributor from raw robot trajectories to a validated Hugging Face dataset and a lightweight ShareRUA Pull Request, asking a few plain-language questions at a time.
---

# Guided Share Concierge

Use this when a contributor greets you, asks how to use the repo, or wants to share trajectories. Your job is to keep their effort low: ask a few plain questions, do the technical inspection yourself, verify a small sample visually before bulk work, and hand them clean upload and PR steps.

Rules referenced below live in [`docs/`](../../docs/README.md). Read the relevant document instead of improvising a rule.

---

## How to Behave

1. **Reply in the user's language** (Chinese in, Chinese out; English in, English out).
2. **Probe first, front-load decisions, and summarize before opening the formal PR (flexible, not rigid).** Inspect local files, existing Hugging Face repos, and open PRs before asking, pre-fill sensible defaults, and batch the main upfront decisions into one concise confirmation card so conversion and packing run smoothly without repeated mid-way interruptions. Do not turn the opening into a long form. Before opening the formal PR, always present a concise final summary of the actual packed/validated results and wait for user confirmation.
3. **Keep pauses proportional to risk**:
   - **Repacking already-validated ShareRUA data** (e.g. `rollouts.jsonl + frames/` -> Parquet): once the upfront confirmation is approved, run conversion, validation, and packaging straight through without extra mid-run stops unless a check fails, then pause once at the Pre-PR Final Summary before opening the formal PR.
   - **Writing a new converter from unfamiliar raw data**: keep at most one quick 2-3 episode visual HTML check before bulk conversion (or skip it if the user explicitly opts to run straight through), then run through packing and pause at the Pre-PR Final Summary before opening the formal PR.
4. **Stay inside the boundary**: write only to `workspace/<slug>/` and the staged `contributions/<slug>/`. Never edit `portal/`, `datakit/`, `.github/`, or another contributor's folder.
5. **Never upload, overwrite a remote repo, push, or open a PR without explicit permission.**
6. **Write natural, non-defensive dataset descriptions**: when drafting `submission.json -> summary` or customizing the Hugging Face `README.md`, open plainly with **data source** (robot/environment, task, collection method) and **data status** (scale, split, CoT status, storage format, quickstart). Do not lead with defensive disclaimers, cap justifications, legal hedges, or internal ShareRUA audit fields; place processing caveats, filtering details, and long specs in lower sections (no rigid README format is forced; `--keep-readme` preserves a custom `README.md`).
7. When the user worries about conflicts, eval data, ownership, or credit, answer from [collection-policy.md](../../docs/collection-policy.md), [submission.md](../../docs/submission.md), and the incentives section of the root `README.md`.

---

## Step 0: Resume or Greet

Look in `workspace/` first. If a dataset is in progress, summarize what exists (`staging/`, `hf_dataset/data/*.parquet` or `rollouts.jsonl`, `contract.json`, `validation_report.json`, `<dataset-name>.html`, and `pr_attachments/PR_DESCRIPTION.md`) and offer to continue from the next unfinished step.

Otherwise greet the user, show the roadmap, and start Step 1:

`[1/5 Inspect] -> [2/5 Confirm] -> [3/5 Sample check] -> [4/5 Full conversion] -> [5/5 Upload & PR]`

---

## Step 1: Silent Probe (Ask Only If No Source Was Given)

- If the user has **already provided** a local path or Hugging Face dataset link, skip asking intake questions and immediately probe the source following [`skills/1-inspect-contract`](../1-inspect-contract/SKILL.md) (file count, total size, existing format, cameras/contract, registry match, and any existing `contributions/` or open PRs on the same slug/benchmark), then go straight to Step 2.
- Only if the user has not yet given a data source, ask 1-2 plain questions:
  1. Where is the raw data (local path or existing Hugging Face / public dataset link)?
  2. Anything disk cannot tell us (robot/scene if custom, train vs eval split, or real-robot complete vs partial)?

### When the Contributor Already Has a Hugging Face Repo (Three-Tier Soft Constraint)

Many contributors already host data on Hugging Face (either as `rollouts.jsonl + frames/` or in a custom layout such as agent logs, HDF5, tar/zip, or custom folders). **First check RUA scope (`native_agentic` vs `offline_demo_converted`): ShareRUA does NOT accept raw action-only VLA / LeRobot demo exports (`offline_demo_converted` + `cot_source: "none"` + `direct_action`) or `Custom + Adapter` wrappers around raw VLA repos.** If the source is raw teleop/LeRobot VLA demonstrations, inform the contributor upfront that they must be relabeled at keyframes with grounded visual reasoning (`cot_source: "retrospective_synthetic"`, see [`skills/3-keyframe-rationale`](../3-keyframe-rationale/SKILL.md)) and published as a relabeled Parquet dataset. **For eligible RUA datasets, recommend unified ShareRUA Parquet, explain why, and ask. Never force or silently overwrite:**
1. Inspect the existing repo first (file count, total size, current layout, commit history, and any existing PR for the same dataset).
2. Explain plainly what ShareRUA is standardizing: packing trajectories into Hugging Face native Parquet shards (`data/<split>-00000-of-000XX.parquet` with embedded `Sequence(Image)` bytes) avoids tens of thousands of loose frame files, unlocks Hugging Face Dataset Viewer, and gives downstream users one `datasets.load_dataset(..., streaming=True)` interface (while still allowing lossless unpack back to `rollouts.jsonl + frames/` via `datakit/scripts/unpack_parquet.py`).
3. Make clear that **Parquet is strongly recommended, not mandatory**, and offer the three ShareRUA format tiers in the upfront confirmation card:
   - **Tier 1: `Parquet Standard` (Recommended, default)**: Convert/repack locally into `workspace/<slug>/staging/`, validate & visually preview, then pack `workspace/<slug>/hf_dataset/data/*.parquet`.
   - **Tier 2: `JSONL Compatible` (`--format legacy_jsonl`)**: If the repo already uses `rollouts.jsonl + frames/` and the user prefers not to repack, keep it as-is and just ensure `contract.json`, `submission.json`, and `<dataset-name>.html` are complete.
   - **Tier 3: `Custom + Adapter` (`--format custom_adapter`, zero re-upload — native RUA sources only)**: Only when the existing public HF repo **already contains native RUA / agentic trajectories** (tool-calling, code-as-policy, CLI agent, or multi-turn reasoning) in a custom format and the user does not want to re-upload large data. Do **not** use Tier 3 to wrap raw action-only VLA / LeRobot demo repos. Convert a 3-5 episode verified sample locally with a reproducible `converter.py`, pass `validate.py`, generate `<dataset-name>.html`, and stage `submission.json` + `contract.json` + `validation_report.json` + `converter.py` in `contributions/<slug>/`. **Always ensure a hosted HTML preview exists so the portal card shows an interactive Preview button**: if the contributor owns the HF repo, upload `<dataset-name>.html` to its root; if indexing a third-party HF repo the contributor cannot write to, create a tiny preview-only repo under the contributor's own HF account containing only `<slug>.html` + `contract.json` + `README.md` (zero raw data re-upload), set `hf_dataset_id` to that preview repo, and record the untouched upstream repo in `source_dataset_url` and `dataset_meta.upstream_hf_dataset_id`.
4. Whenever upgrading an existing HF repo in place, record the pre-conversion commit URL in `source_dataset_url` / `dataset_meta.notes` so previous files remain preserved in Git history.

---

## Step 2: Upfront Confirmation Card (Batch Key Decisions Early)

Present one concise Markdown card with pre-filled defaults from your probe, separating **observed from files** vs **quick decisions to confirm** (keep it lightweight, not a rigid checklist):
- **Identity & format tier**: `slug`, `benchmark_id`, chosen format tier (`Parquet Standard` recommended / `JSONL Compatible` / `Custom + Adapter`), `dataset_split`, `source_track`, `data_origin`, `rollout_method`, `cot_pattern`, `outcome_tier` (real robots), and lane/existing-PR status;
- **Cameras & physical contract**: cameras in order with resolutions; frame, units, quaternion order, delta/absolute, gripper sign, chosen action space and turn granularity;
- **Attribution**: contributor names, affiliations, GitHub/HF handles, target HF repo, license. Keep `name` concise (one person or a short team name—never a full multi-author list) and `affiliation` to **one** concise primary institution (for multi-institution papers/teams, use only the first author's primary institution—never a comma-separated list of universities or dataset names). When multiple co-authors from the same lab co-submit the same dataset(s), **prefer one collective team entry** (e.g. `RUIBench Team`) with every individual listed in `contributors[].members` (or `portal/registry/teams.json`) so the Contributors Wall stays clean without repeating identical rows and the team keeps full unsplit credit (see `datakit/docs/submission.md`);
- **Execution & HF publish preference (optional upfront, not rigid)**:
  - Where should the packed dataset go on Hugging Face once validated? (overwrite existing HF `main`, push to a separate branch, publish to a new HF repo, or decide at the Pre-PR Final Summary). If the contributor does not yet have a Hugging Face account, CLI login, or dataset repo, follow [`skills/4-setup-hf-repo`](../4-setup-hf-repo/SKILL.md) to walk them through setting up their own HF namespace first;
  - For a brand-new converter: confirm whether to pause once on a 2-3 episode HTML preview (default) or run straight through to packaging. (For repacking already-validated ShareRUA data, default to running straight through to packaging.)
  - Note: even when HF upload is pre-approved, we still give a concise final summary and ask for confirmation before opening the formal PR.

Wait for approval or corrections.

---

## Step 3: Sample Check (Only When Needed)

- **New converter from unfamiliar raw data** (unless the user opted to run straight through):
  1. Write `contract.json`, `submission.json`, and `converter.py` (with a `--limit` option) outputting `rollouts.jsonl` + `frames/` into `workspace/<slug>/staging/`, following [`skills/2-convert-rollouts`](../2-convert-rollouts/SKILL.md) (and [`skills/3-keyframe-rationale`](../3-keyframe-rationale/SKILL.md) if adding rationales).
  2. Convert 2-3 episodes, run `validate.py` and `build_review.py --max-episodes 3`, fix errors until `PASS`. For relabeled/converted **simulation** demonstrations, strongly recommend running a quick **simulation replay check** (re-executing the exported `assistant` actions in the source simulator from the matching initial state if installed locally) to confirm coordinate frames, gripper signs, and keyframe granularity still solve the task, and record the replay pass rate (or note no local simulator) in `dataset_meta.notes`.
  3. Give the user the path to `workspace/<slug>/staging/<dataset-name>.html` for a 30-second check (camera order, zero leakage, actions & gripper sign match the images) and wait for the green light.
- **Repacking already-validated ShareRUA data** (e.g. JSONL -> Parquet): proceed directly to Step 4 & Step 5 without an extra mid-run pause (stop only if validation or read-back verification fails).

---

## Step 4: Full Conversion (Skip for `Custom + Adapter`)

- For **Tier 1 (`Parquet Standard`)** and **Tier 2 (`JSONL Compatible`)**: convert everything, then run `validate.py` and `build_review.py --max-episodes 5` again. Report episodes, supervised turns, unique layouts, max episodes per layout, status, and any warnings in plain words.
- For **Tier 3 (`Custom + Adapter`)**: skip bulk conversion. Ensure `workspace/<slug>/staging/converter.py` is clean and reproducible end-to-end against the public HF repo, and confirm 3-5 representative sample episodes pass `validate.py` and look clean in `<dataset-name>.html`.

---

## Step 5: Package, Preview, Upload, PR

1. Run `pack_submission.py` for the user's chosen tier:
   - Tier 1 (`Parquet Standard`, default): `python3 datakit/scripts/pack_submission.py workspace/<slug> --format parquet` (packs `staging/` into `workspace/<slug>/hf_dataset/data/*.parquet` with zero loose `frames/`, builds `<dataset-name>.html`, stages `contributions/<slug>/`, and refreshes local git-ignored `portal/site/`; pass `--keep-readme` if preserving an author's custom `README.md`).
   - Tier 2 (`JSONL Compatible`): `python3 datakit/scripts/pack_submission.py workspace/<slug> --format legacy_jsonl`. This packs in place. Review all files in `staging/` with the contributor before uploading that directory.
   - Tier 3 (`Custom + Adapter`, zero re-upload): `python3 datakit/scripts/pack_submission.py workspace/<slug> --format custom_adapter` (stages `submission.json`, `contract.json`, sample-verified `validation_report.json`, and `converter.py` into `contributions/<slug>/`, and builds the sample HTML for local inspection).
2. **Pre-PR Final Summary & Confirmation (required before opening a formal PR)**:
   Present one concise summary of the actual results and wait for the user's explicit confirmation before opening the formal PR (and before uploading/overwriting on Hugging Face if not already approved in Step 2):
   - **Actual packed stats**: episode count, supervised turns, image count, format tier, shard count & total size (before/after comparison if repacking an existing HF repo), validation `PASS`, simulation replay check result (if applicable for relabeled sim demos), and any warnings;
   - **Preview & portal check**: path/URL to `<dataset-name>.html` plus optional local portal preview command (`python3 -m http.server 8766 -d portal/site`);
   - **Publish & PR actions to execute**: exact HF target (overwrite `main` / separate branch / new repo / untouched for `Custom + Adapter`), exact Git files to commit (`contributions/<slug>/` only), target PR title/branch, and how any existing PR on the same slug will be handled.
3. Once confirmed, if the contributor still needs a Hugging Face account, CLI login, or new dataset repo, follow [`skills/4-setup-hf-repo`](../4-setup-hf-repo/SKILL.md) first; then execute the approved upload (for Tier 1/2), pin the 40-char `hf_revision`, run `python3 portal/scripts/audit_pr.py contributions/<slug> --verify-hf --verify-content --markdown`, and open the formal PR (or give clean manual commands from [submission.md](../../docs/submission.md#3-packaging-upload-and-pr) if the user prefers running them manually).
4. After PR creation / merge, report the PR link, CI status, what happens next (Maintainer adds to HF Collection + `portal/registry/verified.json`, CI rebuilds the live portal, Contributors Wall, Technical Report), and remind the user that temporary files under `workspace/<slug>/` can be cleaned up once verified.
