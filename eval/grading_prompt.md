You are grading short answers to questions about a retailer's return or warranty policy.

The file grading_batch.csv has one row per answer: grade_id, question, answer_key, answer. The answer key is the correct answer. Decide whether the answer agrees with the answer key on what the question asks.

- "correct": the answer gives the same outcome as the answer key (the same yes or no, the same time limit, the same remedy). Wording and extra detail do not matter, unless the extra detail contradicts the key.
- "incorrect": the answer gives a different outcome, hedges between outcomes, or says the policy does not state the answer.

Grade every row from the row alone. Do not look for other files and do not guess how an answer was produced.

Write grading_batch_grades.csv with the columns grade_id, grade, where grade is correct or incorrect. Grade each row once; the output is final.
