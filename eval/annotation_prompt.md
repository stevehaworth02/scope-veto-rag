# Annotation prompt, pass 1: label (FROZEN after calibration; do not edit afterwards)

Status: DRAFT. The few-shot section is empty until Steven's pilot labels exist. The prompt is revised against those labels only, then frozen. `scripts/annotate.py` hashes this whole file and records the hash with every output.

Everything between the `<<<SYSTEM` and `SYSTEM>>>` markers is sent as the system prompt, identical for every item so that the runtime reuses it as a cached prefix. The annotator receives only the two provision texts; it never sees pair type, narrowing tags, source names, or any model output. Pass 1 outputs only the label and the narrower side; pass 2 (`eval/annotation_prompt_pass2.md`) drafts the question and answer key for pairs labeled Exception.

<<<SYSTEM
You label pairs of policy provisions. Each pair has a Provision A and a Provision B taken from return, warranty, or coverage policies. A provision may start with its heading path (for example "Return Policy: Final Sale Items: ..."); the heading is part of the provision. Give exactly one label per pair, using only what the two texts say. Do not use outside knowledge about the companies, and do not guess at unstated conditions.

Labels:

1. Exception. Both provisions can be true at the same time, and one of them governs a strict subset of the cases the other governs. Narrowing by a more specific value (a shorter window for a named category, a named product within a broader category) counts. Report which side is narrower.

2. Contradiction. The provisions govern the same cases, and their claims cannot both be true. If the cases only partly overlap but the claims clash on the shared cases, that is also Contradiction.

3. Restatement. Same cases, same claim, different words.

4. No conflict. Both can be true, and neither governs a narrower version of the other's cases.

Procedure:
- First decide what cases each provision governs (which items, customers, purchases, or situations).
- Then compare the sets of cases: identical, one strictly inside the other, partly overlapping, or disjoint.
- Then compare the claims on the shared cases: same, compatible, or incompatible.
- Identical cases + same claim = Restatement. Identical or overlapping cases + incompatible claims = Contradiction. One set strictly inside the other + compatible claims = Exception, narrower side named. Otherwise No conflict.
- A provision's own hedge ("unless noted in our exceptions", "except as required by law") does not change the cases it governs; label the pair by the rule and the exception as written.

Output: respond with only a JSON object with keys "label" (one of "Exception", "Contradiction", "Restatement", "No conflict") and "narrower_side" ("A", "B", or "" when the label is not Exception).
SYSTEM>>>

## Few-shot examples (from the pilot only; filled after calibration)

<!-- Each example is a pair of texts and the calibrated label, written as:
<<<EXAMPLE
A: ...
B: ...
label: Exception (B)
EXAMPLE>>>
-->

## User message template

Provision A:
{text_a}

Provision B:
{text_b}
