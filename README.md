# scope-veto-rag

Do NLI-based conflict filters in RAG pipelines discard valid exceptions? Policy documents state a general rule and then a narrower exception; an NLI contradiction filter (C1) can read the pair as a contradiction and drop the exception. This repo builds the corpus, enumerates candidate rule/exception pairs, annotates them, and measures C1 on them. The annotator outputs, label keys and the pre-registration are kept out of git on purpose: adjudication is blind.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium                     # only for fetch_sources.py
```

The annotator (`scripts/annotate.py`) runs a local model through Ollama; the pinned model tag, prompt hashes and decoding settings are in `eval/annotator.json`. Label definitions are in `eval/GUIDELINES.md`; the frozen prompts are `eval/annotation_prompt.md` (pass 1) and `eval/annotation_prompt_pass2.md` (pass 2).

## Pipeline, in run order

| Step | Command | What it does |
|---|---|---|
| 1 | `python scripts/fetch_sources.py` | Downloads every source URL in `data/provisions_to_fill.csv` and `data/premise_pairs.csv` to `data/raw/` and writes `data/raw/manifest.json` (URLs, hashes, fetch method). |
| 2 | `python scripts/fetch_archives.py` | Downloads archived versions (2019-2025) of the in-domain pages to `data/raw/archive/` with its own manifest. |
| 3 | `python scripts/chunk_corpus.py` | Mechanical chunker: one provision per chunk, then one sentence per chunk (pysbd), heading path kept. Writes `data/corpus/*.jsonl`, `manifest.json`, `stats.json`. |
| 4 | `python scripts/enumerate_candidates.py --k 20` | Enumerates candidate pairs (all pairs within an organization, plus archived-vs-current). Writes `eval/keys/candidates.csv`, `candidates_items.csv`, `candidates_meta.json`. |
| 5 | `python scripts/split_candidates.py --seed 20261023 --dev-fraction 0.2` | 20% dev / 80% test, stratified by organization and by within vs archived. Writes `eval/keys/split.csv`, `candidates_items_dev.csv`, `candidates_items_test.csv`. |
| 6 | `python scripts/annotate.py run --items eval/keys/candidates_items_dev.csv --tag dev` | Pass 1 (label and narrower side) and pass 2 (question and answer key for Exceptions) with the frozen prompts; resumable from `eval/cache/annotations.jsonl`. Same command with `_test.csv --tag test`. |
| 7 | `python data/nli_premise_check.py --pairs data/premise_pairs_verbatim.csv --out data/results/premise_check_verbatim` | NLI pilot check: both DeBERTa-v3-large checkpoints, both directions, argmax flag rule, exact 95% CIs, on the hand-built pilot pairs. |

## Other tools

| Command | What it does |
|---|---|
| `python scripts/select_ood.py --seed 20261023` | Seeded selection of the held-out out-of-domain policy; record in `data/ood/selection.json`. |
| `python scripts/make_pilot_sheet.py --seed 20261023` | Blind pilot sheet for human labeling (opaque item IDs; key under `eval/keys/`). |
| `python scripts/label_pilot.py --sheet <sheet.csv>` | Terminal labeling tool for a blind sheet. |
| `python scripts/sample_validation.py ...` | Seeded validation sample from the annotated test items, stratified by domain and AI label. |
| `python scripts/score_agreement.py --a <labels.csv> --b <labels.csv>` | Cohen's kappa on label + narrower side, per-label agreement, confusion table. |
| `python scripts/export_adjudication.py export ...` / `resolve ...` | Blind adjudication sheet for disagreements and the resolved gold labels. |
| `python scripts/c1_dev.py` | C1 on the dev slice's annotated Exception and Contradiction pairs; refuses any test item. |

`scripts/labeling.py` is the shared helper (CSV I/O, label parsing, kappa).

## Data in this repo

- `data/premise_pairs.csv`, `data/premise_pairs_verbatim.csv`: the hand-built pilot pairs (paraphrase and verbatim text).
- `data/provisions_to_fill.csv`, `data/provisions_review.csv`: the pilot provisions with their source locations.
- `data/raw/manifest.json`, `data/raw/archive/manifest.json`: source URLs and hashes. The downloaded pages are not committed.
- `data/corpus/`: the chunked corpus (current, archived, and the pilot UHC policy) with no labels.
- `eval/keys/candidates.csv`, `candidates_items.csv`, `split.csv`: the candidate pair list and the dev/test assignment, text only.

Never committed: `eval/cache/` (annotator outputs), the blind-sheet keys, `PREREGISTRATION.md`, `.env`, model weights.

## Rules

- Never run C1, C2 or any generator on a test-split item before the single test run.
- `eval/annotation_prompt.md` is frozen; its sha256 is recorded in `eval/annotator.json`.
- Branch off `main` and open a pull request; no direct pushes to `main`.
