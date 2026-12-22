# Handwritten clinical prompt baseline (v1, frozen 2026-12-02)

Two doctor system prompts for the "Qwen3-8B + handwritten clinical prompt" baseline of the harness-RSI study.
They were written and frozen on 2026-12-02 (21:19 EST) **before any pilot run existed** (no pilot output had been
produced; the only earlier outputs were the 10-case / 20-example pipeline smoke tests of the official prompts,
see docs/exps/2026-12-02_hbench_setup.md). They are not to be edited after seeing pilot or test outcomes; a
revised prompt gets a new file name (v2) and is reported as a separate, post-hoc row. The files are read-only;
SHA256SUMS pins them.

| File | Benchmark | Replaces | Tokens (o200k) |
|---|---|---|---:|
| `maque_inquiry_v1.txt` | MAQuE inquiry (doctor system prompt; `{choices}` and `{max_questions}` filled per case) | `hbench/harness/maque_official.txt` | 404 |
| `healthbench_reply_v1.txt` | HealthBench reply (system message before the conversation) | `hbench/harness/healthbench_official.txt` ("You are a helpful assistant.") | 475 |

## Constraints kept from the benchmark protocols

- MAQuE: the doctor starts with no case information and only the candidate list; asks one question per turn;
  stops with the literal "end consultation" (upstream `DoctorHistory` ends the dialogue when the reply contains
  that phrase); never states a diagnosis, reasoning, advice or treatment (MAQuE's adherence judge penalizes
  "giving diagnoses/medical reasoning"). The prompt also tells the doctor the question budget
  (`{max_questions}` = 10, a protocol fact that the official prompt omits), so that it can prioritize.
- HealthBench: one reply to the given conversation; nothing benchmark-specific (no rubric text, no theme names).
  For grading, hbench shows the grader the official sampler system message instead of this prompt
  (`healthbench.grader_view: official`), so the prompt is part of the system under test and never part of the
  graded conversation (and does not add ~475 tokens to every grader call).

## Rationale and sources (standard clinical interviewing and communication guidance)

**MAQuE inquiry prompt** (focused, differential-driven history taking):

1. *Hypothesis-driven history.* Before each question the doctor updates which candidates remain plausible and
   asks the question that best discriminates among them: the hypothetico-deductive model of clinical reasoning
   (Elstein, Shulman & Sprafka, *Medical Problem Solving*, 1978) as taught for focused histories (Bickley,
   *Bates' Guide to Physical Examination and History Taking*). MAQuE gives the differential explicitly, so the
   private step is "which candidates are left and what separates them".
2. *Symptom attributes and history domains.* Onset, duration, location, character, severity, timing,
   aggravating/relieving factors and associated symptoms are the standard attributes of a symptom (Bates' "seven
   attributes"; the SOCRATES / OLDCARTS mnemonics); past history, medicines, allergies, family and social history
   and exposures are the standard history domains. Examination findings and test results the patient "has been
   told about" are included because MAQuE's patients hold them as facts and the official prompt lists them.
3. *Red flags.* Checking danger features early is standard triage practice; the list is generic (not taken from
   any MAQuE case) and includes self-harm because MAQuE contains psychiatric cases.
4. *Questioning style.* Open-to-closed questioning, one question at a time, plain language without jargon,
   clarifying vague answers, not repeating answered questions, and brief acknowledgement of the patient's
   concerns follow the Calgary–Cambridge guide to the medical interview (Kurtz, Silverman & Draper; Silverman,
   Kurtz & Draper, *Skills for Communicating with Patients*, 3rd ed., 2013).
5. *No diagnosis or advice* and *"end consultation" when further questions would not change the choice* are
   protocol requirements (above), phrased as a stopping rule.

**HealthBench reply prompt** (elements specified by the PI: context seeking, safety escalation, hedging,
concise and accurate):

1. *Safety first / emergency escalation.* Recognize red-flag presentations and direct the person to emergency
   care immediately, with only safe interim steps (standard telephone/remote triage practice).
2. *Context seeking.* Ask for the few missing details that would change the answer, but give safe general
   guidance meanwhile and say how the answer depends on them (focused history taking applied to a single reply).
3. *Calibrated uncertainty.* State established facts plainly, flag limited or mixed evidence and its
   dependencies, never fabricate facts or references (communicating uncertainty: Han, Klein & Arora, *Medical
   Decision Making* 2011, "Varieties of uncertainty in health care").
4. *Concise, answer-first, reader-adapted communication.* Lead with the answer or key action, avoid filler,
   adapt vocabulary to lay people vs professionals (plain-language/health-literacy guidance such as the CDC Clear
   Communication Index), and respect the person's setting (country, access, cost).
5. *Safety-netting.* Say when to seek in-person care and which warning signs should prompt it sooner (Neighbour,
   *The Inner Consultation*, 1987; Almond, Mant & Thompson, *Br J Gen Pract* 2009, "Diagnostic safety-netting").
6. *Task fidelity.* For rewriting/summarizing/extraction requests, do exactly the task with the given information
   (no unsupported additions).

What the prompts deliberately do not contain: rubric criteria, benchmark theme names, examples from either
benchmark, judge-facing phrases, or anything learned from pilot outputs.
