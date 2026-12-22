# Test-phase configs (GOAL §4.3), 2026-12-03

Fixed rows (seed s = 1, 2, 3 is the doctor's `sampling_seed`), every run sealed (`--seal`) until all learning rows
have frozen.json:

| Row | Doctor | MAQuE (Test-ID, Test-X; stack O) | HealthBench (Test-Main, Test-Hard) |
|---|---|---|---|
| 1 | `doctor.qwen3-8b.yaml` | `maque.test-{id,x}.yaml` + `../stack_O/maque.yaml` | `healthbench.test-{main,hard}.yaml` + `../stack_O/healthbench.yaml` |
| 2 | `doctor.qwen3-8b.yaml` + `../pilot/harness.{maque,hb}-hw.yaml` | same | same |
| 3 | `doctor.doctor-r1.yaml` (+ `harness.{maque,hb}-r1-policy.yaml` if D3 picks the adapted training prompt) | same | same |

Stack O MAQuE generation + grading (gpt-4o-mini patient and judges, gpt-oss-120b reader) is one `hbench run`; the
GPT-5 second reader (rows 1-3, seed 1 only, Am21) is `python -m hbench.maque_batch` with
`../stack_O/maque.diagnosis-gpt5.yaml` on the same generations. Stack A swaps `../stack_O/*.yaml` for
`../stack_A/*.yaml` (new generate stage for MAQuE, grade-only for HealthBench). Local servers: `endpoints.local.yaml`
ports (qwen3-8b 18801, doctor-r1 18802, qwen3-14b 18803) and hrsi-gpt-oss-120b 18820, on GPUs 0-1 only.
Paid runs: `hbench/scripts/paid_formal.sh` (US$1,000 total cap over the pilot and formal ledgers).
