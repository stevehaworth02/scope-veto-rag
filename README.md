# AI-generated README
# scope-veto-rag

Code and data for **Filtering Away the Fine Print: Do Conflict-Aware RAG Systems Discard Valid Exceptions?**

Conflict filters in RAG pipelines drop retrieved passages that look contradictory. Policy documents state general rules and then narrower exceptions ("Returns are accepted within 30 days" / "Final-sale items may not be returned"), and an NLI filter can read that pair as a contradiction and drop the exception. This repo tests whether that happens and whether a scope check can veto the drop.

## Research questions

1. **Test 1 (C0 vs C1):** Do NLI-based conflict filters discard valid exceptions?
2. **Test 2 (C1 vs C2):** Does the scope veto keep those exceptions while still removing real contradictions?

## Conditions

| Condition | Filter | Purpose |
|---|---|---|
| C0 | None | Ceiling: generator sees everything retrieved |
| C1 | DeBERTa-v3-large MNLI contradiction drop | Operational baseline |
| C2 | C1 + scope veto | Our method |

C2 only acts on pairs C1 labels CONTRADICTION. If one passage's condition list strictly contains the other's, the veto fires and both passages are kept and linked as rule/exception. Every other outcome (equal lists, no containment, failed extraction) defers to C1. C2 never chooses which passage is dropped.

## Repository layout

```
data/
  raw/            source documents as downloaded
  chunks/         provision-level chunks (JSONL)
  ood/            held-out UHC policy (do not tune on this)
eval/
  items.jsonl     30 hand-built evaluation items
  annotations/    double-annotated subset (10 items)
  scope_gold.jsonl  gold condition lists for extraction accuracy
cache/
  retrieval/      top-k passage IDs per query
  scope/          extracted scope signatures
src/
  chunking/  retrieval/  extraction/  filters/  generation/  metrics/
configs/          seed, temperature, k, model IDs
scripts/          entry points for each pipeline stage
results/
  test1_c0_vs_c1/  test2_c1_vs_c2/  ood/
tests/            unit tests for the containment rule
notebooks/        error analysis
```

## Setup

```bash
git clone https://github.com/stevehaworth02/scope-veto-rag.git
cd scope-veto-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
huggingface-cli login
```

Llama 3.1 8B Instruct (`meta-llama/Llama-3.1-8B-Instruct`) is gated on Hugging Face. Each team member needs to request access with their own account before generation will run. Pin the exact NLI checkpoint in `configs/` so everyone uses the same one.

## Running the pipeline

Retrieval and scope extraction run once and are cached. The filter is the only stage that changes between conditions.

```bash
python scripts/run_retrieval.py        # writes cache/retrieval/
python scripts/run_extraction.py       # writes cache/scope/
python scripts/run_condition.py --condition c0
python scripts/run_condition.py --condition c1
python scripts/run_condition.py --condition c2
python scripts/evaluate.py --test 1    # C0 vs C1
python scripts/evaluate.py --test 2    # C1 vs C2
python scripts/evaluate.py --ood       # held-out healthcare policy, no retuning
```

Each run writes to its own folder under `results/` along with a copy of the config it used.

## Data

**In-domain:** Bob's Furniture and Walmart corporate governance documents.

**Out-of-domain:** UnitedHealthcare Medical Policy MP.004.32, Breast Reduction Surgery. It states a general exclusion followed by narrower provisions that restore coverage under added conditions.

**Chunking:** one self-contained provision per chunk, split at the document's own numbered or bulleted boundaries rather than a fixed token window, so a rule and its exception land in separate chunks.

### File formats

Chunks (`data/chunks/*.jsonl`):

```json
{"id": "p33", "doc": "walmart_returns", "section": "4.2", "text": "Final-sale items may not be returned."}
```

Scope signatures (`cache/scope/*.jsonl`):

```json
{"id": "p33", "conditions": {"item": "any", "sale": "final"}, "claim": "not returnable"}
```

Evaluation items (`eval/items.jsonl`):

```json
{"qid": "q17", "group": "exception", "question": "...", "gold_answer": "...", "rule_id": "p32", "exception_id": "p33"}
```

`group` is one of `exception`, `rule_only`, or `contradiction`.

**Passage IDs are permanent.** Once chunks are frozen, never renumber or reuse an ID. Eval items, caches, and results all reference them.

## Evaluation set

30 hand-built items:

- 15 questions whose correct answer depends on an exception
- 8 questions the general rule answers correctly with no exception
- 7 genuinely contradicting passage pairs, created by rewriting existing provisions with earlier effective dates

Two annotators independently label the same 10 items, and we report agreement.

## Metrics

- **Exception retention rate:** share of rule/exception pairs where the exception survives filtering. Computed on filter output, so a low score implicates the filter alone.
- **Discrimination:** precision and recall on scoped exception vs contradiction.
- **Scope extraction accuracy:** extracted condition lists vs `eval/scope_gold.jsonl`. C2 cannot outperform its extractor, so this is reported separately.
- **Inter-annotator agreement** on the 10 overlap items.

## Reproducibility controls

- Generation at temperature 0, fixed seed, one prompt template
- Retrieval and extraction cached once and committed
- Where passages are dropped, drop order follows retrieval rank, identically in C1 and C2
- Open-weight models only, so there is no API drift between runs

## Working conventions

- Branch off `main` and open a pull request; no direct pushes to `main`.
- Regenerating anything in `cache/` changes every downstream result. Do it in its own PR and tell the team.
- Do not look at or tune against `data/ood/` until the final OOD run.
- Model weights, the Hugging Face cache, and `.env` are gitignored.

## Team

| Member | Area |
|---|---|
| Rinkle Rose Renny | Introduction, research questions, contributions |
| Devagya Gupta | Related work |
| Shrinaath Narasimhan | Data collection and curation (`data/`) |
| Steven Haworth | Approach, experiments, evaluation (`src/filters/`, `src/metrics/`, `eval/`) |

University of Wisconsin–Madison
