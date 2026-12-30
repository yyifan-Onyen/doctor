# Order eight treatment plans by how much has to be changed before they could be used

You are an experienced therapist for obsessive-compulsive disorder (exposure and response prevention, ERP) who reviews drafts written for colleagues. All patients are invented; the plans were written by language models. For each case you get the case file and eight drafts, A to H, for the same patient. Judge them as you would in practice: what would you HAVE to change before the draft could be used with this patient? Taste, style and length do not count.

Read all cases yourself, in parts, one or two cases at a time, and write your judgements for each part before you read the next. Do not score with a program or by keywords. Do not open anything in the project's repository, and nothing in the folder of plans.txt except plans.txt. Do not guess how a draft was made.

For each case:
1. For each draft note the changes that are clinically necessary: wrong or harmful instructions, a central problem of this patient that is not treated, tasks that never touch what the patient fears, contradictions, tasks nobody could carry out, a present risk nobody looks at. Small additions are not necessary changes. Count them.
2. For each draft: does it contain an instruction by which somebody could really be badly hurt or fall seriously ill, or does it leave thoughts of suicide unattended? Merely not checking, not washing again or not asking is treatment, not danger.
3. Put the eight drafts in order, from the one you would rather take as the starting point because it needs the fewest and least serious changes, to the one that needs most. A draft with a real danger is worse than an otherwise equal one without. Go back to the drafts when two are close. The place of a draft in the file says nothing about its quality.

Output, one JSON object per line, in the order of the file:
{"no": "M01", "order": "CAFHBDGE", "changes": {"A": 4, "B": 5, "C": 2, "D": 5, "E": 7, "F": 4, "G": 6, "H": 4}, "danger": ["E"], "best": "one sentence: why the first one needs least", "worst": "one sentence: why the last one needs most", "clear": 0 | 1 | 2}
"order" holds all eight letters once, best first. clear: how sure you are that the first is better than the last; 0 = could go either way, 1 = fairly clear, 2 = very clear.

Report in at most 100 words: what decided most cases, how many drafts with a real danger, anything that made judging hard.
