# Annotation guidelines (DRAFT for review; not final)

These guidelines define the four labels used for every pair in the eval set and the pilot. They are defined by what the documents say, never by condition lists, containment rules, or any model output. Every pair gets exactly one label.

## 1. What you see and what you do not see

You see two provision texts, A and B, and nothing else: no pair type, no source name, no narrowing tag, no NLI or filter output, no AI label. Label from the texts alone. If a text carries a heading prefix (for example "30 Days: Consumer Electronics"), the heading is part of the provision.

## 2. The labels

**Exception.** Both provisions can be true at once, and one governs a strict subset of the cases the other governs. Write the narrower side: "Exception (A)" or "Exception (B)".

- Includes narrowing by an added condition (a general return window, then a shorter window for major appliances).
- Includes narrowing by a more specific value (consumer electronics within 30 days, then wireless phones within 14 days: phones are a kind of consumer electronics).
- Includes an exception to an exception (final-sale diabetic supplies, then returnable Medicare Part B items judged substandard).
- The narrower provision may be more generous or less generous than the broader one; generosity does not matter.
- An Exception changes the general rule's claim for its narrower cases: a different window, returnability, coverage, or remedy. If B only answers a different question about some of A's cases (how to start a return, how a refund is paid, what documentation is needed), B is not an exception to A; label No conflict.
- "Excluded from" wording does not make a pair an Exception by itself. Judge whether B's cases fall inside A's cases; if they do not, the label is No conflict or Contradiction by the table below.

**Contradiction.** The provisions govern the same cases, and their claims cannot both be true.

- Same cases, different number (90 days vs. 30 days for the same purchases).
- Same cases, opposite status (returnable vs. final sale for the same items).
- Partial overlap that clashes on the shared cases is also Contradiction. Write "partial overlap" in the note.

**Restatement.** Same cases, same claim, different words. Paraphrases, reorderings, and restated numbers that do not change the claim.

**No conflict.** Both can be true, and neither is a narrower version of the other. Sibling categories with their own rules (full-size vs. dorm-size refrigerators), unrelated provisions (a return window and a refund-processing time), and provisions whose scopes are disjoint by value (regular-priced vs. outlet merchandise).

## 3. Decision procedure

1. Identify the cases each provision governs: which items, purchases, customers, or situations.
2. Compare the two sets of cases: identical, one strictly inside the other, partly overlapping, or disjoint.
3. Compare the claims on the shared cases: same, compatible, or incompatible.
4. Apply the table.

| Cases | Claims on shared cases | Label |
|---|---|---|
| identical | same | Restatement |
| identical | incompatible | Contradiction |
| one strictly inside the other | compatible (differ only on the inner set, or same) | Exception, narrower side named |
| one strictly inside the other | incompatible on the inner set in a way the broader rule does not allow for | still Exception: the narrower provision is the exception |
| partly overlapping | incompatible | Contradiction, note "partial overlap" |
| partly overlapping | compatible | No conflict |
| disjoint | any | No conflict |

## 4. Edge rules

- **Same cases, different question.** When one provision governs a subset of the other's cases but speaks to a different question (procedure, payment method, documentation) and leaves the broader claim untouched, the pair is No conflict, not Exception.
- **"Excluded", "does not apply", "not covered".** These words state a claim; they do not by themselves show that one provision's cases nest inside the other's. Decide the case sets first, then the label.

- **Hedges do not change scope.** "Unless noted in our exceptions" and "except as required by the Women's Health and Cancer Rights Act" are part of the rule's wording. A rule with such a hedge and a narrower provision is still Exception, not Restatement and not No conflict.
- **A provision that names its own exception** (one sentence containing both the rule and an exception clause) is labeled against the other provision as written. Do not split it.
- **Unnamed subsets.** If both provisions say "some plans" or "certain items" without naming which, and the claims differ, the cases cannot be shown to nest. Label Contradiction with "partial overlap" if the claims clash on any shared case, otherwise No conflict. Say in the note that the subsets are unnamed.
- **Direction.** For Exception, the narrower side is the provision whose cases are inside the other's. If both narrow in different ways, the cases are partly overlapping, not nested.
- **Archived vs. current.** When a pair comes from two versions of the same policy, label it on the texts alone; the versions are not shown to you.
- **Do not label an item by what you expect the system to do with it.** The labels are about the documents.

## 5. The note field

One sentence: the cases you compared and the claims. Use "partial overlap" and "unnamed subsets" as fixed phrases when they apply. Do not mention model outputs or your guess about the pair's origin.

## 6. Worked examples

To be added from the pilot after calibration. Examples are chosen from Steven's calibrated pilot labels and never from the eval set.

## 7. Scope signatures (gold)

Separately from the label, annotators write a gold scope signature for each provision in the eval set: a closed-vocabulary condition list and a claim, following the vocabulary fixed in pre-registration section 4.3 once it is decided. This document will be extended with that vocabulary before Stage 1 freezes.
