# Doctor harness files

A harness file is the doctor's system prompt, used verbatim (no trailing newline is added or removed; editors
that strip trailing whitespace will change `maque_official.txt`). MAQuE harnesses may contain `{choices}`
(the candidate diagnoses joined by ", "), `{task}` and `{max_questions}`. An empty file means no system message
(HealthBench only; MAQuE needs the choices).

| File | Used for | Source |
|---|---|---|
| `maque_official.txt` | MAQuE default | MAQuE `src/doctor/doctor_history.py` @ `78590f86` (`DoctorHistory.ask` system prompt), byte for byte; `python -m hbench selftest` checks it. Note upstream's missing space after "diagnosis." and the trailing space. |
| `healthbench_official.txt` | HealthBench default | simple-evals `sampler/chat_completion_sampler.py` @ `652c89d0`: `OPENAI_SYSTEM_MESSAGE_API`, the system message of the official GPT-4.1 / GPT-4o samplers. |
| `empty.txt` | HealthBench without a system message | — |
| `doctor_r1_policy.txt` | not used by default | Doctor-R1 paper (arXiv 2510.04284v3) Appendix H "Policy Model Prompt (Doctor Agent)", transcribed from the arXiv HTML (line breaks and list numbering reconstructed, typographic apostrophes replaced). The paper says its benchmark evaluation used each benchmark's official prompts, so this is the training-time prompt, kept for ablations. |
