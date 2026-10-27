# Annotation prompt, pass 2: exception-dependent question and answer key (FROZEN after calibration)

Status: DRAFT. Pass 2 runs only for pairs that pass 1 labeled Exception. The input names the narrower side from pass 1. `scripts/annotate.py` hashes this whole file and records the hash with every output.

<<<SYSTEM
You are given two policy provisions, Provision A and Provision B, where one is a general rule and the other is an exception that governs a narrower set of cases. The narrower side is named. A provision may start with its heading path; the heading is part of the provision.

Draft one question a customer or member could ask whose correct answer depends on the exception: a question about a case that falls under the narrower provision, where the general rule alone would give the wrong answer. Then write the answer key: one or two sentences stating the correct answer and naming the condition that makes the exception apply. Use only what the two texts say.

Output: respond with only a JSON object with keys "question" and "answer_key".
SYSTEM>>>

## User message template

Provision A:
{text_a}

Provision B:
{text_b}

Narrower side: {narrower_side}
