# Submission: Metadata, Hosting, and Pull Requests

This is the single source of truth for `submission.json`, what goes to Hugging Face versus Git, how a PR is reviewed, and how replacements work. Schema: [schemas/submission.schema.json](schemas/submission.schema.json).

---

## 1. `submission.json`

| Field | Required | Notes |
| --- | --- | --- |
| `schema_version` | yes | `"sharerua.submission.v1"` |
| `slug` | yes | `^[a-z0-9][a-z0-9_-]{2,63}$`; also the PR folder name `contributions/<slug>/` |
| `title`, `summary` | title yes | Short human-readable description |
| `benchmark_id` | yes | An id from [`registry/benchmarks/`](../registry/benchmarks/) or `custom_<name>` |
| `contribution_type` | no | `new_dataset` (default), `public_dataset_conversion`, `keyframe_rationale_augmentation`, `replacement_dataset` |
| `source_track`, `cot_source` | yes | See [data-format.md](data-format.md#2-source-tracks-source_track) |
| `dataset_split`, `training_eligible` | recommended | See [collection-policy.md](collection-policy.md#4-train-vs-eval-splits) |
| `contributors` | yes | List of `{name, github, hf, affiliation}`; used for the Contributors Wall and Technical Report co-authorship |
| `hf_dataset_id` | yes | `<your-org-or-user>/<dataset-name>` under **your own** Hugging Face namespace |
| `license` | yes | e.g. `MIT`, `Apache-2.0`, `CC-BY-4.0` |
| `holdout_verified`, `holdout_statement` | verified yes | Confirms train/eval separation was checked |
| `source_dataset_url` | no | For public dataset conversions |
| `dataset_meta` | yes | See below |

No placeholders: `datakit/scripts/validate.py` rejects `TODO`, `<your-hf-org>`, and similar unfinished values in `title`, `hf_dataset_id`, and contributor names, and requires `hf_dataset_id` to contain a `/`.

### Contributor & Affiliation Formatting (`contributors`)

Keep `contributors` clean and uniform so the Contributors Wall and homepage org strip stay readable:
- **`name` (one person or one concise team/project name per entry)**:
  - Individual direct contributor: personal name (e.g., `"Sicheng Xie"`).
  - External paper or community-curated public project: use the **concise project/team short name** (e.g., `"RAX Team"`, `"EP-100 Team"`, `"CaPtain Team"`, `"Agent as Policy Team"`, `"PEAR Team"`) rather than an individual paper author or a full author list.
  - **Do not** concatenate a full paper author list into one `name` (bad: `"Mengzhao Jia, Yang Lin, Xixin Zhang, Zhihan Zhang and Meng Jiang"` or `"Runhan Huang and the RAX team"`), and **do not** put raw lists of unrelated dataset names in `name`.
- **`affiliation` (single concise primary institution; optional `A / B` dual affiliation)**:
  - Use **one** concise primary institution per entry (e.g., `"Harvard University"`, `"HKUST"`, `"MIT HAN Lab"`, `"CUHK MMLab"`).
  - If an individual contributor genuinely belongs to two organizations, you may write `"Org A / Org B"` (e.g., `"StarVLA / MSRA"`, `"ZJU / HKU"`); the portal attributes the dataset to both organizations at `0.8x` credit weight on each side (see [credit-and-ranking.md](credit-and-ranking.md)).
  - For multi-institution papers or project teams, use **only the first author's first (primary) institution**.
  - **Do not** paste multi-university lists (bad: `"Harvard University, NVIDIA, UC Berkeley, MIT and Stanford University"`) or benchmark/source lists (bad: `"NVIDIA GR00T, VLA-Arena, LIBERO and RoboTwin"`) into `affiliation`. Put full multi-author and multi-institution citations in `source_dataset_url` and `README.md`.

### Declaring or Updating Team Members (Optional)

When a dataset is submitted under a collective team name (e.g. `ShareRUA Maintainers`, `OpenETA 团队`, `Embodied First Exam Team`), the main Contributors Wall keeps a single clean row for the team, while the **Detail Modal** displays the individual members behind it (with clickable GitHub / Hugging Face links). Teams can add or update their member list in either of two ways:

1. **In your dataset PR (`contributions/<slug>/submission.json`)**: add an optional `members` array inside the team's `contributors[]` object (accepts plain name strings or `{name, github, hf, role}` objects):
   ```json
   "contributors": [
     {
       "name": "Example Lab Team",
       "affiliation": "Example University",
       "github": "example-lab",
       "members": [
         { "name": "Alice Zhang", "github": "alicezhang" },
         { "name": "Bob Li", "github": "bobli" }
       ]
     }
   ]
   ```
2. **Via a lightweight PR to `portal/registry/teams.json`** (recommended for teams spanning multiple datasets, or updating names/handles later without touching every `submission.json`):
   ```json
   "Example Lab Team": {
     "affiliation": "Example University",
     "members": [
       { "name": "Alice Zhang", "github": "alicezhang" },
       { "name": "Bob Li", "github": "bobli" }
     ]
   }
   ```
`portal/scripts/build_site.py` merges and deduplicates both sources automatically.

### `dataset_meta`

| Field | Requirement | Values / example |
| --- | --- | --- |
| `data_origin` | required | `evaluation_rollout`, `rl_rollout`, `teleop_demo`, `scripted_demo`, `public_dataset_conversion`, `other` |
| `rollout_method` | recommended | Short method label, e.g. `zero_shot_vlm`, `grpo_rl_rollout`, `human_teleop`, `code_as_policy` |
| `cot_pattern` | recommended | See the list below |
| `execution_paradigm` | optional (recommended for non-direct RUA) | `direct_action`, `tool_calling`, `code_as_policy`, `cli_coding_agent`, `hierarchical_harness`, `hybrid` |
| `trace_fidelity` | optional (recommended) | `wire_exact`, `sanitized_native`, `projected_execution`, `offline_converted` |
| `derived_from` | optional | Upstream slug or Hugging Face repo ID when submitting a dual-view projection (e.g. EEF projection of a Code Mode dataset) |
| `outcome_tier` | required for real robots | `success_complete`, `goal_directed_partial`, `split_by_episode_meta` ([collection-policy.md](collection-policy.md#5-real-robot-outcome-tiers)) |
| `harness`, `policy_or_agent`, `environment`, `task_families` | recommended | e.g. `starRoboEval`, `Qwen3.5-9B SFT`, `LIBERO` or `real`, `["pick_and_place"]` |
| `success_filter` | recommended | `success_only`, `goal_directed_partial`, `includes_failures`, `recovery_branches`, `unfiltered` |
| `collection_period`, `language`, `notes`, `cot_pattern_note` | optional | e.g. `2026-12`, `en` |

`cot_pattern` values:
- `none_direct_action`: actions only, no `<think>`.
- `stepwise_visual_cot`: turn-by-turn visual reasoning from online policy or evaluation rollouts.
- `keyframe_rationale`: grounded rationales attached to sparse demonstration keyframes.
- `error_recovery_branch`: failure detection, recovery, or replanning traces.
- `code_execution_trace`: programmatic control, Python sandbox policies, and execution receipts.
- `tool_use_trace`: structured function/MCP tool calls, active-perception tool loops, and tool receipts.
- `subtask_plan_cot`: long-horizon subtask decomposition and progress tracking.
- `other`: describe it in `cot_pattern_note`.

Leave uncertain optional fields empty rather than guessing.

### Hugging Face Dataset Card (`README.md`)

ShareRUA does not force a rigid `README.md` template. `pack_submission.py` generates a clean default Dataset Card (use `--keep-readme` if you already have a custom `README.md`). When writing `summary` or editing `README.md`:
- Lead with clear, plain-language **data source** (environment/robot, tasks, how trajectories were collected) and **data status** (scale, split, reasoning/CoT, storage format, and quickstart snippet).
- Keep the opening concise and objective; avoid leading with defensive compliance disclaimers, cap justifications, or internal audit jargon. Place filtering/capping details, caveats, and long schema tables in lower or collapsible sections.

---

## 2. Format Tiers & What Goes Where

ShareRUA recommends a unified **Parquet Standard** format on Hugging Face, while keeping adoption flexible for contributors who already host their own Hugging Face repos:

| Format Tier | Portal Badge | Hugging Face Repo | Git PR (`contributions/<slug>/`, `<= 1 MiB`) |
| --- | --- | --- | --- |
| **1. Parquet Standard (Recommended)** | `Parquet Standard` | `data/<split>-00000-of-000XX.parquet` (~256 MiB/shard, embedded images, zero loose `frames/`), `contract.json`, `submission.json`, `validation_report.json`, `<dataset-name>.html`, `README.md` | `submission.json`, `contract.json`, `validation_report.json` (with shard SHA256s), optional `converter.py` |
| **2. JSONL Compatible (`--format legacy_jsonl`)** | `JSONL Compatible` | `rollouts.jsonl`, `frames/`, `contract.json`, `submission.json`, `validation_report.json`, `<dataset-name>.html`, `README.md` | `submission.json`, `contract.json`, `validation_report.json` (`rollouts.jsonl` SHA256), optional `converter.py` |
| **3. Custom + Adapter (`--format custom_adapter`)** | `Custom + Adapter` | **Existing public custom HF repo that already hosts native RUA / agentic trajectories** (zero re-upload; not for raw action-only VLA / LeRobot demo repos); optionally add `contract.json` + `<dataset-name>.html` | `submission.json`, `contract.json`, sample-verified `validation_report.json` (3-5 converted sample episodes), and **required** reproducible `converter.py` |

Use the repository name from `hf_dataset_id` as the preview file stem, preserving its case. For `my-org/my-dataset`, upload `my-dataset.html` at the root of the Hugging Face dataset repository (for Tier 1 & 2) and link it in the PR description. For Tier 3 (`Custom + Adapter`) pointing to a third-party HF repo you cannot write to, generate a lightweight 3–5 episode `<slug>.html` with `build_review.py` and host just `<slug>.html` + `contract.json` + `README.md` in a small preview repo under your own HF account (`hf_dataset_id`), while recording the untouched upstream repo in `source_dataset_url` and `dataset_meta.upstream_hf_dataset_id` so the ShareRUA portal card displays an interactive **Preview** button with zero raw-data re-upload.

| Location | Contents |
| --- | --- |
| **Local authoring** (`workspace/<slug>/staging/`) | Converter output: `rollouts.jsonl`, `frames/`, `contract.json`, `submission.json`, `converter.py` (also the Tier 2 upload directory, so keep unrelated files out) |
| **Pure HF upload folder** (`workspace/<slug>/hf_dataset/`) | Built by `pack_submission.py` for Tier 1 only (`data/*.parquet`, zero loose `frames/`) |
| **Git PR: `contributions/<slug>/`** | Only `submission.json`, `contract.json`, `validation_report.json`, and optional/required `converter.py`. Total `<= 1 MiB`, no `.html`, no `.zip`, no media |
| **PR conversation** (`workspace/<slug>/pr_attachments/`) | Paste `PR_DESCRIPTION.md` with the HTML preview link or custom adapter reproduction instructions |

A data PR touches exactly one `contributions/<slug>/` folder and nothing else (not `portal/`, `datakit/`, `.github/`, or another contributor's folder). CI enforces this. Proposing a new benchmark is a separate PR type, see [`portal/registry/README.md`](../../portal/registry/README.md).

---

## 3. Packaging, Upload, and PR

Choose **one** path below. Replace `<slug>` and `<your-org>/<dataset-name>` with your slug and `hf_dataset_id`. For a new Tier 1 or 2 repository, run `hf auth login` and `hf repo create <your-org>/<dataset-name> --repo-type dataset` before uploading (first time using Hugging Face? Follow [`datakit/skills/4-setup-hf-repo/SKILL.md`](../skills/4-setup-hf-repo/SKILL.md) for a step-by-step account, token, and repo setup guide). Upload only after packing succeeds and you have checked the directory printed by the packer.

**Tier 1 — Parquet Standard.** Install `pyarrow` in the packing environment. Explicit `--format parquet` stops if it is missing. Omitting the flag selects `auto`, which falls back to JSONL and changes the upload directory to `staging/` when PyArrow is unavailable.

```bash
python3 datakit/scripts/pack_submission.py workspace/<slug> --format parquet
hf upload <your-org>/<dataset-name> workspace/<slug>/hf_dataset --repo-type dataset
```

**Tier 2 — JSONL Compatible.** Packing happens in place. Review the entire contents of `staging/` before publishing, including any local scripts or notes. Exclude anything you do not intend to share.

```bash
python3 datakit/scripts/pack_submission.py workspace/<slug> --format legacy_jsonl
hf upload <your-org>/<dataset-name> workspace/<slug>/staging --repo-type dataset
```

**Tier 3 — Custom + Adapter.** Keep the existing public HF repository untouched. Provide a reproducible `converter.py` and 3–5 validated sample episodes in `staging/`. Skip the upload.

```bash
python3 datakit/scripts/pack_submission.py workspace/<slug> --format custom_adapter
```

**All tiers.** Packing prepares the HTML preview, stages the contribution files and runs a local preflight. Optionally preview the site in another terminal and check the public HF repository as CI does.

```bash
python3 -m http.server 8766 --bind 127.0.0.1 --directory portal/site
```

```bash
python3 portal/scripts/audit_pr.py contributions/<slug> --verify-hf --verify-content --markdown
```

Then commit only `contributions/<slug>/` and open a PR with the contents of `workspace/<slug>/pr_attachments/PR_DESCRIPTION.md`.

---

## 4. Review

To inspect the full portal with an open PR applied, download its `portal-preview` artifact from the Actions run in `rua-index/ShareRUA`. The [local preview instructions](../../README.md#preview-the-portal-in-the-contribution-repository) cover your working copy, an open PR and the merged branch.

On every PR, CI runs `portal/scripts/audit_pr.py --verify-hf --verify-content`, which checks:
1. Required JSON files exist, the folder is `<= 1 MiB`, and no `.html` / `.zip` / media was committed.
2. `validation_report.json` reports `PASS` and was generated from the committed `contract.json`.
3. Lane coexistence and Wave-1 caps against the registry and existing contributions ([collection-policy.md](collection-policy.md#2-lanes-and-parallel-coexistence)).
4. The HF repo is public and matches the declared format tier:
   - `Parquet Standard`: declared `data/*.parquet` shards and `<dataset-name>.html` exist and every shard's LFS SHA256 matches `validation_report.json`.
   - `JSONL Compatible`: root `rollouts.jsonl` and `<dataset-name>.html` exist and LFS SHA256 matches `validation_report.json`.
   - `Custom + Adapter`: the existing HF repo is public and non-empty, and `contributions/<slug>/converter.py` is committed in the PR (zero re-upload required).
5. The reported volume matches the hosted data. Episodes and supervised turns are counted from the footers of every declared Parquet shard (or from `rollouts.jsonl`), and up to two random Parquet row groups are re-validated. For windowed datasets, `stats.windows` must match the hosted rows and `stats.episodes` must not exceed them. If the data cannot be read, the audit fails. `Custom + Adapter` counts cannot be checked this way and are reported as a warning.
6. `<dataset-name>.html` (hosted on HF or reproduced locally for Tier 3) embeds real images, matches the declared cameras, and has no leakage in user text.

The portal never serves a contributor's HTML file itself. It extracts the embedded data and renders it again with the official template, so custom markup or scripts in `<dataset-name>.html` do not appear on the portal.

Maintainers then spot-check physical plausibility and visual grounding in `<dataset-name>.html` and give one of three verdicts:

| Verdict | Meaning |
| --- | --- |
| `APPROVE` | Maintainer adds the dataset to `huggingface.co/shareRUA`, records its `slug` in maintainer-only `registry/verified.json`, and merges in one step. CI then rebuilds the portal and Contributors Wall. |
| `REQUEST_CHANGES` | Fixable defects; revise the same submission. |
| `REPLACE` | Structural defects (wrong contract throughout, pervasive leakage, contaminated train/eval split, or superseded by a better version). |

Official certification fields (`in_sharerua_collection`, `superseded_by`) live exclusively in maintainer-only [`registry/verified.json`](../registry/verified.json), never in a contributor's `submission.json`. Contributors may preview their submission locally via `pack-submission --preview-site`, while official certification happens only when a maintainer merges. The maintainer procedure is in [`skills/maintainer-review-pr`](../skills/maintainer-review-pr/SKILL.md).

---

## 5. Replacing an Existing Submission

If an existing dataset has contract errors, CoT leakage, split contamination, or similar defects and you have a better version:

- Submit your own `contributions/<new_slug>/` with `contribution_type: "replacement_dataset"` and a `supersedes` object: `slug` of the old submission, `quality_issue` (`physical_contract_errors`, `cot_leakage`, `holdout_contamination`, `wrong_action_units`, `fabricated_rationales`, `low_coverage`, `other`), an evidence-based `reason`, and a `discussion_url`.
- Never edit the old contributor's folder.
- Maintainers notify the original author (default 7-day window), weigh the evidence, and decide. The replacement must not regress contract correctness, split isolation, CoT grounding, or coverage.
- If replaced, the maintainer records `superseded_by: "<new_slug>"` and `in_sharerua_collection: false` on the old slug in `registry/verified.json` (without modifying the original author's `contributions/<old_slug>/`). The old Hugging Face repo stays online and the original author keeps their credit on the Contributors Wall.
