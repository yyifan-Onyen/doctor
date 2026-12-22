# Adapted doctor harnesses (outside hbench/harness/ so that the hrsi run keys, which hash hbench/harness/*.txt, stay
# unchanged while the 2026-12-02 learning runs resume)

| File | Used for | Source |
|---|---|---|
| `doctor_r1_policy_maque.txt` | GOAL §2.3 Doctor-R1 prompt candidate (b) for MAQuE, pilot decision D3 | `../harness/doctor_r1_policy.txt` (Doctor-R1 paper App. H) adapted to the MAQuE protocol on 2026-12-03, before any run with it: the task names the candidate list (`{choices}`); "provide a professional diagnosis and treatment plan" became "making a diagnosis"; rule 3 forbids telling the patient a diagnosis or advice (MAQuE adherence); the "sufficient information" branch answers `<answer> end consultation </answer>` instead of a recommendation. Everything else verbatim. |
| `doctor_r1_policy_healthbench.txt` | candidate (b) for HealthBench, D3 | same source adapted to one reply per conversation: objective 1 asks for a single-turn reply to the latest message; rule 2 merges the question / recommendation branches (ask for missing key information in the reply, otherwise assess and recommend); the `<think>` / `<answer>` output format is kept, so `answer_tag: answer` extracts the reply. |
