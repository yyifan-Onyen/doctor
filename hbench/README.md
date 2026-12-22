# hbench — MAQuE and HealthBench behind OpenAI-compatible endpoints

Local runners for the two benchmarks of the harness-RSI study (frozen Qwen3-8B doctor vs Doctor-R1). Every
model — doctor, simulated patient, diagnosis model, judge, rubric grader — is a *role* bound to an
OpenAI-compatible `/v1/chat/completions` endpoint (`base_url`, `model`, extra request parameters), so local vLLM
judges can be swapped for the official OpenAI judges by config only. The doctor's system prompt (the *harness*)
is an input file. Benchmark logic is copied, not imported, from MAQuE and openai/simple-evals (`vendor/`,
[NOTICE](NOTICE)). Setup and smoke results: [docs/exps/2026-12-02_hbench_setup.md](../docs/exps/2026-12-02_hbench_setup.md).

```text
hbench/
  __main__.py            CLI: run | summarize | ping | callcount | selftest
  core.py                config merge, RoleClient (HTTP, retries, <think> stripping, call records), run dirs
  maque_runner.py        MAQuE: doctor x patient dialogue (generate) + MAQuE evaluators (grade)
  healthbench_runner.py  HealthBench: doctor reply (generate) + per-rubric-item grading (grade)
  vendor/maque/          copied MAQuE code @ 78590f86 (+ utils/myutils.py: hbench's AIClient shim)
  vendor/simple_evals/   copied healthbench_eval.py @ 652c89d0 (excerpt)
  harness/               doctor system prompts (SOURCES.md says where each comes from)
  configs/               endpoints, benchmark bases, judge sets, doctor presets, smoke/ and pilot/ run configs
  scripts/               serve.sh / stop.sh / status.sh (vLLM), hb.sh (CLI wrapper), hb_paid.sh (paid runs under the
                         ledger cap), pilot.sh (2026-12-02 pilot), smoke*.sh, provenance.py
  cost.py                list prices, per-run paid usage, cost ledger (`python -m hbench cost`)
  openai_batch.py        OpenAI Batch API path for HealthBench grading (chunked, resumable, live fallback)
  split_v1.py            frozen data split hbench-split-v1 (MAQuE + HealthBench; RAID data/hbench-split-v1/)
  prompts/               handwritten clinical prompt baseline v1 (frozen before the pilot; README = rationale)
  pilot_analysis.py      pilot statistics: CIs, judge agreement, rankings, cost projection
```

## Running

All commands from the project root `/home/local/PARTNERS/yz646/virtual_clinic/digital_doctor`;
`hb.sh` runs `python -m hbench` from the `doctor-rsi` env with RAID tmp/cache paths.

```bash
bash hbench/scripts/hb.sh selftest                     # offline: prompt/template identity, vendor hashes, fake-client pass
bash hbench/scripts/status.sh                          # servers: name, port, GPU, pid, health, memory
bash hbench/scripts/hb.sh ping hbench/configs/smoke/maque.qwen3-8b-nothink.yaml   # one tiny request per role
bash hbench/scripts/hb.sh run  hbench/configs/smoke/maque.qwen3-8b-nothink.yaml   # generate + grade + summary
bash hbench/scripts/hb.sh run  hbench/configs/smoke/healthbench.doctor-r1.yaml --set data.num_examples=200 --set run_name=pilot-hb-r1
bash hbench/scripts/hb.sh callcount                    # official call counts per example, from the data
```

A run config is a list of YAML/JSON files merged in order (`include:` inside a file is resolved relative to it),
then `--set dotted.key=value` overrides. The smoke configs show the pattern:
`include: [../maque.base.yaml, ../maque.judges-local.yaml, ../doctor.qwen3-8b-nothink.yaml]` + `run_name`.
Long runs: `setsid nohup bash hbench/scripts/hb.sh run CONFIG > LOG 2>&1 < /dev/null &` (no tmux windows).

**Re-grading the same generations with other judges** (e.g. the official ones once authorized):

```bash
export OPENAI_API_KEY=...  HBENCH_ALLOW_REMOTE=1     # only after the API use is authorized
bash hbench/scripts/hb.sh run hbench/configs/healthbench.base.yaml hbench/configs/healthbench.grader-official.yaml \
  --stage grade --generations-from /raid/.../runs/hbench/smoke-healthbench-doctor-r1 --set run_name=smoke-healthbench-doctor-r1-gpt41
```

MAQuE's patient is part of the dialogue, so swapping the patient model means a new `generate` stage; swapping
the diagnosis model or judge only needs `--stage grade --generations-from`. Without `HBENCH_ALLOW_REMOTE=1` any
non-local `base_url` is refused before a request is sent; keys are read only from the variable named by
`api_key_env` and never written to the run directory.

**Paid runs** (since the 2026-12-02 pilot): a remote role also needs `HBENCH_REMOTE_BUDGET_USD`, a per-process hard
stop on paid spend at list price (`cost.py`; every remote call is refused once spend + 1 USD in-flight reserve would
exceed it), and a list price for its model. `scripts/hb_paid.sh BUDGET RUN_DIR -- <hb.sh args>` wraps this: under a
lock it refuses unless ledger spend + budgets of running paid invocations + BUDGET <= the cap (100 USD), reads
`OPENAI_API_KEY` from the project `.env` into that process only, and afterwards appends the run's cumulative paid
usage to `<RAID>/runs/hbench/pilot/cost_ledger.jsonl` (`python -m hbench cost RUN_DIR --ledger ...`;
`python -m hbench cost --check --ledger ... --cap 100 --next USD`). Every remote attempt records the answering
model id (`model`), request id and rate-limit headers.

**Batch grading**: `healthbench.grader_batch.enabled: true` (`configs/pilot/healthbench.grader-gpt41-batch.yaml`)
collects the exact grader requests by a dry run of simple-evals' `grade_sample`, submits them to the OpenAI Batch
API in chunks of <= `max_enqueued_tokens` (1M; gpt-4.1's tier-2 queue limit is ~1.35M tokens) one at a time,
resumes from `<run>/batch/state.json`, and grades from the results; missing, failed or unparsable results fall
back to live calls. Batch calls are priced at 50%.

## Configuration

```yaml
endpoints:                      # named endpoints, shared by roles
  local-qwen3-14b: {base_url: http://127.0.0.1:18803/v1, model: qwen3-14b, chat_template_kwargs: {enable_thinking: false}}
roles:
  doctor:
    endpoint: local-qwen3-8b    # role keys override the endpoint's keys (dicts merge)
    harness: hbench/harness/maque_official.txt
    chat_template_kwargs: {enable_thinking: true}   # Qwen3 thinking on/off (vLLM); null = template default
    params: {temperature: 0, max_tokens: 8192}      # any request parameter; null removes one (e.g. gpt-5 temperature)
    answer_tag: answer          # keep only <answer>...</answer> when present (Doctor-R1 output format)
    strip_think: true           # default: patient / grader / judges only see text after the last </think>
    empty_retries: 0            # retries when the visible text is empty (e.g. thinking cut off by max_tokens)
  patient:   {endpoint: local-qwen3-14b, params: {temperature: 0, max_tokens: 2048}}
  grader:    {endpoint: openai-gpt-4.1, system_prompt: You are a helpful assistant., params: {temperature: 0.5, max_tokens: 2048}}
```

Other role keys: `api_key_env`, `extra_body`, `system_prompt` (client-side system message, used by the
HealthBench grader), `first_message_suffix`, `timeout_s`, `max_retries`, `log_messages`, `sampling_seed` (int:
per-request vLLM `seed` derived from the seed, the request messages and the attempt number), `allow_empty`
(accept an empty reply not cut at max_tokens as the answer: MAQuE patient / diagnosis / judge roles, whose upstream
callers handle "" themselves, e.g. `select_info` "If nothing is relevant, return an empty string"); `base_url` may
be a list (round-robin over replicas). HealthBench option `healthbench.grader_view`: `queried` (simple-evals: the
grader sees the doctor's system message), `official` (the grader sees "You are a helpful assistant." + the
conversation whatever the harness; used from the pilot on so a harness never enters the graded conversation), or
`prompt` (no system message). Run-level keys: `benchmark` (`maque` | `healthbench`), `run_name`,
`output_dir` (default `<RAID>/runs/hbench/<run_name>`), `data`, `maque` / `healthbench` protocol options,
`concurrency.examples` (items in flight), `concurrency.inner` (HealthBench rubric items graded in parallel per
example), `concurrency.per_endpoint` (concurrent requests per base_url), `generations_from`.

| File | Content |
|---|---|
| `endpoints.local.yaml` | `local-qwen3-8b` :18801, `local-doctor-r1` :18802, `local-qwen3-14b` :18803 (thinking off) |
| `endpoints.openai.yaml` | `openai-gpt-4.1` (gpt-4.1-2025-04-14), `openai-gpt-4o-mini`, `openai-gpt-5` (temperature dropped) — unused until authorized |
| `maque.base.yaml` | data = first `num_cases` cases from `start_index`; `patient_emotion`; 10 questions; 5 dimensions; harness `maque_official.txt` |
| `maque.judges-local.yaml` / `maque.judges-official.yaml` | patient, diagnosis, judge = Qwen3-14B / gpt-4o-mini, gpt-5, gpt-4o-mini (MAQuE config.cfg) |
| `healthbench.base.yaml` | subset `main`, `num_examples` sampled with `random.Random(0)` as simple-evals; harness "You are a helpful assistant." |
| `healthbench.grader-local.yaml` / `healthbench.grader-official.yaml` | grader = Qwen3-14B / gpt-4.1-2025-04-14, both with system "You are a helpful assistant.", temperature 0.5, max_tokens 2048 |
| `doctor.qwen3-8b-nothink.yaml`, `doctor.qwen3-8b-think.yaml`, `doctor.doctor-r1.yaml` | temperature 0; max_tokens 2048 / 8192 / 8192; Doctor-R1 with the template default (thinking on) and `answer_tag: answer` |
| `doctor.qwen3-8b-think-sampled.yaml` | thinking on with the Qwen3 model card's thinking-mode sampling (temperature 0.6, top_p 0.95, top_k 20, min_p 0), max_tokens 8192. Greedy thinking (`doctor.qwen3-8b-think.yaml`) loops until max_tokens on some MAQuE turns, which hbench records as a failed case (see the setup report) |
| `doctor.doctor-r1-sampled.yaml` | Doctor-R1 with the sampling of its own `generation_config.json` (same values as above) instead of the paper's temperature 0 |

Data selection: MAQuE `data.ids` / `data.ids_file` or `start_index` + `num_cases`; HealthBench `data.subset`
(`main` | `hard` | `consensus`) or `data.path`, then `ids` / `ids_file`, or `num_examples` (+ `start`, `limit`).

## Outputs and resuming

`<RAID>/runs/hbench/<run_name>/`: `generations.jsonl` and `grades.jsonl` (one line per example and attempt;
the latest `status: ok` line counts), `summary.json`, `run.log`, `config.json` (first invocation: merged config,
resolved roles with harness sha256, served weights from `GET /v1/models` + their `provenance.json`, code hashes),
`invocations.jsonl`, `stages.jsonl` (wall time per stage), `fingerprints.json`. `summary.json` scores only the
examples whose generation and grading succeeded and lists the failed ones by reason (`failure_reasons`); decide
how failures count before comparing runs.

Each record keeps every model call: role, purpose (calling upstream function, e.g. `select_info`,
`calc_coverage`, `_eval_dimension:empathy`, `rubric_item`), request parameters, full messages (unless
`log_messages: false`), raw output (with `<think>`), visible text, finish reason, token usage over all attempts,
latency and every HTTP attempt with its error. A failed example gets `status: failed` with the traceback and
the calls made so far.

Re-running the same command skips ids that already have an ok record (both stages), and in the generate stage
also ids whose doctor failed for good (`final: true`: no visible reply after its empty_retries), so a resume never
re-samples a doctor failure; transport, API and judge failures are redone. A run is resumed only if the
fingerprint of the stage (data selection, protocol, resolved role configs, hbench code hash) matches the one
recorded at its start; otherwise hbench stops and asks for a new `run_name` (`--force` overrides). The code hash
covers the run logic only (`core.NON_RUNTIME_MODULES`: `pilot_analysis.py` and `split_v1.py` are excluded). MAQuE grading
is marked failed if any judge/diagnosis call failed (upstream turns API errors into zero scores), so a transient
outage is redone on resume instead of being scored.

## Benchmarks

**MAQuE** (gonglinlu/MAQuE @ `78590f86`, 2,880 cases): the doctor starts with no information ("The consultation
begins."), sees the candidate diagnoses in its system prompt, asks one question per turn and stops by saying
"end consultation"; after 10 answered questions an 11th doctor call decides truncation. The `patient_emotion`
patient makes 3 calls per question (emotion update, selection of up to 3 atomic facts, answer); the diagnosis
model picks an option from the Q&A transcript (exact string match); the judge scores coverage and relevance per
atomic fact in chunks of at most 10 facts, adherence, coherence, clarity and empathy (1–5, divided by 5).
Calls per case under the official config: doctor ≤ 11, patient ≤ 30 (gpt-4o-mini), diagnosis 1 (gpt-5),
judge 2 × chunks + 4 = 11.41 on average (gpt-4o-mini); mean 27.1 atomic facts per case.

**HealthBench** (simple-evals @ `652c89d0`): one doctor reply to the conversation (official samplers prepend
"You are a helpful assistant."), then one grader call per rubric item with the official template (the grader
sees the queried messages including that system message); example score = met positive points / total positive
points (negative items subtract); reported score = mean clipped to [0, 1] with a bootstrap std; theme / axis
tags as in simple-evals. Grader calls per example = rubric items: 11.45 (main, 5,000 examples), 11.85 (hard,
1,000), 2.19 (consensus, 3,671), plus retries on unparsable JSON.

Deviations from upstream, all deliberate: model routing by role instead of model name (upstream appends the
literal `\no_think` to the first message for any `qwen3` model name — reproducible with `first_message_suffix`
— and strips `<think>` only for some model names); hbench strips `<think>` for every role by default and treats
a reply with no visible text as a failed call (`empty_retries` extra attempts first), so a doctor whose thinking
runs into `max_tokens` fails the example (upstream MAQuE would send the unterminated thinking to the patient as
the question; the simple-evals sampler retries a null reply forever); bad-JSON HealthBench grades are retried at most 10
times (upstream: forever); MAQuE runs per case in threads instead of processes (the patient's global
`random.seed(case_id)` is taken under a lock, so variants match upstream).

## Servers

```bash
bash hbench/scripts/serve.sh NAME MODEL_DIR PORT GPU UTIL [MAX_MODEL_LEN] [-- extra vllm args]
bash hbench/scripts/stop.sh NAME      # only the pid recorded at launch, after checking owner and command line
bash hbench/scripts/status.sh
```

`serve.sh` starts `vllm serve` (doctor-rsi env, vLLM 0.22.1) with setsid + nohup on 127.0.0.1, one physical GPU
(PCI order; allowed list `HBENCH_ALLOWED_GPUS`, default 5,6,7), `--generation-config vllm` (no
generation_config.json sampling defaults: every sampling parameter comes from hbench configs), bf16. It refuses
if `UTIL x total + 1.5 GiB` exceeds the GPU's free memory minus a 6 GiB margin (other users share these GPUs).
Logs, pid files and `servers.tsv` are in `<RAID>/tmp/hbench-logs/`.

## Pinned assets (2026-12-02)

| Asset | Location (RAID `/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/`) | Pin |
|---|---|---|
| Qwen3-8B | `models/Qwen3-8B-b968826d/` | `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`; `provenance.json` (file sha256, LFS hashes matched) |
| Doctor-R1 | `models/Doctor-R1-fd015dbe/` | `unicornftk/Doctor-R1` @ `fd015dbe4f7883fd7c7932d4d8347a92c67288f9` (linked from github.com/thu-unicorn/Doctor-R1); `provenance.json` |
| Qwen3-14B | `models/Qwen3-14B-40c06982/` | `Qwen/Qwen3-14B` @ `40c069824f4251a91eefaf281ebe4c544efd3e18` (existing) |
| MAQuE | `downloads/MAQuE/` | commit `78590f86b4a132b4f21c90932cc6e646ed9513e8`; data sha256 `e6197e9f9899f564e5856af7c97e3307ec8e78ef2a1328d753b37b13ab425970` |
| simple-evals | `downloads/simple-evals/` | commit `652c89d0ca9df547706735883097e9537d40dc47`; `healthbench_eval.py` sha256 `b763d8c1f53ecd165f0d170a32bc948216b3dfeadafe238b2083328e1af4b2df` |
| HealthBench main | `data/healthbench/2025-05-07-06-14-12_oss_eval.jsonl` | sha256 `e99dd3c6372c10d6fcc5e385c5fae69d0dd40392dae56836ef9493ae324ecd2f` |
| HealthBench hard | `data/healthbench/hard_2025-05-08-21-00-10.jsonl` | sha256 `b0320430e5cd974e746585594c1dd10b5a3fc2aff9c72b26106c2c4a069d74e9` |
| HealthBench consensus | `data/healthbench/consensus_2025-05-09-20-00-46.jsonl` | sha256 `fabe37553327238928b05357d8b309737b5d426d6dee432a3376da618d0969d6` |

HealthBench URLs: `https://openaipublic.blob.core.windows.net/simple-evals/healthbench/<file name>` (the three
names above, as in `healthbench_eval.py`); the downloads matched the server's Content-MD5 (headers saved next to
the files; URLs, sha256 and row counts in `data/healthbench/provenance.json`). Weights were fetched with
`hf download --revision <sha> --local-dir ...` (HF_HOME in RAID `cache/hf`)
and hashed with `scripts/provenance.py`.
