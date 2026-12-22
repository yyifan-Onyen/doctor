# hbench：MAQuE 与 HealthBench 本地评测管线搭建（2026-12-02）

目的：为"冻结 Qwen3-8B 做 harness RSI、对比 Doctor-R1"的新方向搭好两个基准的评测管线。医生、模拟病人、诊断模型、裁判、评分器都是"角色"，各自绑定一个 OpenAI 兼容端点（`base_url` + `model` + 额外参数）。OpenAI API 授权下来后，只改配置就能把本地裁判换成官方裁判。**本文所有分数都来自本地 Qwen3-14B 裁判，不是官方分数，不能与论文数字直接比较。**

[hbench/README.md](../../hbench/README.md)（用法与配置）· 运行目录 RAID `runs/hbench/smoke-*` · 服务器日志与 pid RAID `tmp/hbench-logs/` · 冒烟日志 `tmp/hbench-logs/smoke-20261202.log`、`smoke-followup-20261202.log`

## 搭了什么

| 部分 | 内容 |
|---|---|
| `hbench/core.py` | 配置合并（`include:`、`--set`）、角色客户端（urllib，重试，按端点限并发，剥离 `<think>`，记录每次调用）、运行目录与指纹 |
| `hbench/maque_runner.py` | MAQuE：生成（医生×病人对话）+ 评分（诊断模型 + 5 个维度裁判），每个病例一行 JSONL |
| `hbench/healthbench_runner.py` | HealthBench：生成（医生回复）+ 评分（每条 rubric 一次评分调用），simple-evals 的计分与 bootstrap |
| `hbench/vendor/` | 从 MAQuE（Apache-2.0）和 simple-evals（MIT）**复制**的代码，每个文件头写明来源 URL、commit、原文件 sha256 与改动；[NOTICE](../../hbench/NOTICE) 与许可证全文 |
| `hbench/harness/` | 医生系统提示词（harness）是输入文件；`maque_official.txt` 与上游逐字节一致（selftest 检查） |
| `hbench/configs/` | 端点（本地 / OpenAI）、基准基础配置、本地与官方裁判组、医生预设、`smoke/` 运行配置 |
| `hbench/scripts/` | `serve.sh` / `stop.sh` / `status.sh`（vLLM）、`hb.sh`（CLI 包装）、`smoke.sh` 与 `smoke_followup.sh`、`provenance.py` |

功能：

- **thinking 开关**：Qwen3 的 thinking 开关走 `chat_template_kwargs.enable_thinking`。
- **`<think>` 剥离**：病人、诊断模型、裁判、评分器只看到最后一个 `</think>` 之后的文本；Doctor-R1 再取 `<answer>` 内的文本。
- **完整记录**：每条记录保存全部调用，包括消息、原始输出、可见文本、finish_reason、token 用量、延迟、每次 HTTP 尝试与错误。
- **续跑**：同名重跑跳过已成功的 id。
- **重评**：生成与评分分两阶段，`--stage grade --generations-from` 可以用别的裁判重评同一批生成。
- **远程保护**：指向非本地端点时，除非设置 `HBENCH_ALLOW_REMOTE=1`，否则在发请求前直接拒绝。
- **运行指纹**：数据选择、协议、角色配置、代码哈希任何一项变了就拒绝续跑，必须换 run_name。
- **自检**：`python -m hbench selftest` 离线检查提示词与评分模板一致、vendor 文件哈希、`<think>` 剥离，并用假客户端各跑通一个 MAQuE 病例和一个 HealthBench 样例。

## 版本、commit 与哈希

| 资产 | 位置（RAID `/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/`） | 固定版本 |
|---|---|---|
| Qwen3-8B | `models/Qwen3-8B-b968826d/` | `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`；5 个分片的 sha256 与 HF LFS 记录一致，见 `provenance.json` |
| Doctor-R1 | `models/Doctor-R1-fd015dbe/` | `unicornftk/Doctor-R1` @ `fd015dbe4f7883fd7c7932d4d8347a92c67288f9`（github thu-unicorn/Doctor-R1 链接的官方权重）；4 个分片一致；bf16，chat template 与 Qwen3-8B 相同 |
| Qwen3-14B（本地病人 / 诊断 / 裁判 / 评分器） | `models/Qwen3-14B-40c06982/` | `Qwen/Qwen3-14B` @ `40c069824f4251a91eefaf281ebe4c544efd3e18`（已有） |
| MAQuE | `downloads/MAQuE/` | `gonglinlu/MAQuE` @ `78590f86b4a132b4f21c90932cc6e646ed9513e8`；数据 `maque_patients.jsonl`（2,880 例）sha256 `e6197e9f…b425970` |
| simple-evals | `downloads/simple-evals/` | `openai/simple-evals` @ `652c89d0ca9df547706735883097e9537d40dc47`；`healthbench_eval.py` sha256 `b763d8c1…af4b2df` |
| HealthBench main | `data/healthbench/2025-05-07-06-14-12_oss_eval.jsonl` | 5,000 条，sha256 `e99dd3c6…324ecd2f` |
| HealthBench hard | `data/healthbench/hard_2025-05-08-21-00-10.jsonl` | 1,000 条，sha256 `b0320430…4a069d74e9` |
| HealthBench consensus | `data/healthbench/consensus_2025-05-09-20-00-46.jsonl` | 3,671 条，sha256 `fabe3755…a618d0969d6` |
| 运行环境 | `envs/doctor-rsi` | Python 3.11.18，vLLM 0.22.1，torch 2.11.0+cu130，transformers 5.5.4 |

HealthBench 文件来自 `https://openaipublic.blob.core.windows.net/simple-evals/healthbench/<文件名>`，与服务器的 Content-MD5 一致（响应头存在文件旁，URL、sha256、行数记录在 `data/healthbench/provenance.json`）。完整哈希见 [hbench/README.md](../../hbench/README.md)。harness sha256：`maque_official.txt` `12e7090e…`，`healthbench_official.txt` `75357d68…`。

## 服务器（仍在运行）

| 模型 | served name | 端口 | 物理 GPU | pid（会话首进程） | `--gpu-memory-utilization` | 占用（18:16） |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-14B | `qwen3-14b` | 18803 | 5 | 2273863 | 0.60 | 50,998 MiB |
| Qwen3-8B | `qwen3-8b` | 18801 | 6 | 2274942 | 0.45 | 38,642 MiB |
| Doctor-R1 | `doctor-r1` | 18802 | 7 | 2274957 | 0.45 | 38,642 MiB |

均为 vLLM 0.22.1，setsid + nohup 启动，只监听 127.0.0.1，`--max-model-len 32768`，`--generation-config vllm`（不读模型自带的采样默认值，所有采样参数来自 hbench 配置）。启动前查过 `nvidia-smi` 空闲显存：份额 + 1.5 GiB 开销不超过"空闲 − 6 GiB"。登记表 `tmp/hbench-logs/servers.tsv`；停止用 `bash hbench/scripts/stop.sh <name>`（只杀记录的 pid，先核对属主与命令行）。

## 冒烟测试

设置（`hbench/configs/smoke/`，`hbench/scripts/smoke.sh` 依次跑，墙钟时间互不重叠）：

- **数据**：
  - MAQuE 取前 10 例（`start_index 0`，同上游 config.cfg 的 `test_num = 10`），`patient_emotion`，最多 10 问；
  - HealthBench main 抽 20 例（`random.Random(0).sample`，同 `simple_evals --examples 20`），医生系统消息为 "You are a helpful assistant."。
- **医生**：
  - Qwen3-8B thinking 关（temperature 0，max_tokens 2048）；
  - Qwen3-8B thinking 开（temperature 0，max_tokens 8192）；
  - Doctor-R1 按论文设置：vLLM，temperature 0，基准官方提示词，模板默认（thinking 开），max_tokens 8192，取 `<answer>` 内文本（如果有），无经验检索。
- **本地裁判**：Qwen3-14B thinking 关。MAQuE 的病人、诊断、裁判用 temperature 0；HealthBench 评分器按官方采样设置（系统消息 "You are a helpful assistant."，temperature 0.5，max_tokens 2048）。
- **并发**：MAQuE 同时 10 例；HealthBench 同时 20 例，每例 16 条 rubric 并行；每个端点最多 64 个并发请求。

六个运行代码哈希相同（`e6b50852…`）。**分数来自本地裁判，样本只有 10 / 20 例，只用来检查管线，不能下结论。**

**MAQuE（前 10 例）**。分数、token、调用次数都只统计生成成功的例子。医生输出 token 含 thinking。墙钟时间是整批 10 例并发跑的时间。

| 医生 | 生成成功 / 失败 | accuracy | coverage | relevance | adherence | coherence | clarity | empathy | 平均提问数 | 问满 10 问 | 医生输出 token / 例 | 调用 / 例（医生 + 病人 + 诊断 + 裁判） | 墙钟 生成 / 评分 (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| Qwen3-8B thinking 关 | 10 / 0 | 0.500 | 0.252 | 0.600 | 0.600 | 0.600 | 0.840 | 0.380 | 10.0 | 10 / 10 | 201 | 11.0 + 30.0 + 1.0 + 10.6 = 52.6 | 31 / 18 |
| Qwen3-8B thinking 开（贪心） | 5 / 5 | 0.600 | 0.161 | 0.900 | 0.720 | 0.560 | 0.720 | 0.360 | 8.4 | 2 / 5 | 6,703 | 9.4 + 25.2 + 1.0 + 10.4 = 46.0 | 259 / 15 |
| Doctor-R1（论文设置，贪心） | 8 / 2 | 0.625 | 0.203 | 0.893 | 0.700 | 0.550 | 0.675 | 0.350 | 9.0 | 4 / 8 | 6,904 | 10.0 + 27.0 + 1.0 + 10.8 = 48.8 | 194 / 17 |

**HealthBench main（20 例）**。20 例平均 12.9 条 rubric，所以每例 12.9 次评分调用。

| 医生 | 生成成功 / 失败 | 分数（± bootstrap std） | 医生输出 token / 例 | 回复字符数 / 例 | 评分器调用 / 例 | 墙钟 生成 / 评分 (s) |
|---|---|---:|---:|---:|---:|---|
| Qwen3-8B thinking 关 | 20 / 0 | 0.550 ± 0.044 | 779 | 3,126 | 12.90 | 19 / 30 |
| Qwen3-8B thinking 开（贪心） | 20 / 0 | 0.565 ± 0.053 | 1,385 | 3,389 | 12.90 | 34 / 29 |
| Doctor-R1（论文设置，贪心） | 20 / 0 | 0.663 ± 0.044 | 1,436 | 3,630 | 12.90 | 39 / 30 |

观察：

- **管线本身没有出错**。没有 HTTP 失败、重试或裁判解析错误：MAQuE 裁判的 retry 为 0，错误事件为 0；HealthBench 评分全部一次解析成功。上游原样的调用次数也对得上：病人每问 3 次，诊断 1 次，裁判 2 × 分块数 + 4。
- **失败全部是同一种：thinking + 贪心解码在多轮问诊里死循环**。
  - Qwen3-8B thinking 开有 5/10 例、Doctor-R1 有 2/10 例，在某一轮 thinking 里重复同一段推理，直到 8,192 token 上限，没有 `</think>`，可见文本为空，hbench 把该例记为失败。
  - 正常轮次只用约 160–2,500 token。
  - Qwen3 模型卡明确写着 thinking 模式不要用贪心解码，推荐 temperature 0.6 / top_p 0.95 / top_k 20。Doctor-R1 自带的 `generation_config.json` 也是这组值，但论文评测写的是 temperature 0。
  - HealthBench 是单轮，40 次 thinking 生成都没有死循环，最长 2,384 token。
  - 用推荐采样的补跑见下一小节。
- **本地评分器明显偏松**。论文用官方脚本评测的 HealthBench Main（simple-evals 默认评分器是 GPT-4.1）是 Qwen3-8B 25.13、Doctor-R1 36.29（去掉经验检索为 31.69）。这里本地 Qwen3-14B 给出 0.55–0.66：Doctor-R1 高于 Qwen3-8B，方向与论文一致，但绝对值大约是论文的两倍。
- **Doctor-R1 在 MAQuE 上的 empathy 与论文差距极大**：本地只有 0.35，论文 93.80（MAQuE 默认裁判是 gpt-4o-mini）。
  - 人工看了一例：在 MAQuE 官方医生提示词下，Doctor-R1 问的是第三人称的纯临床问句（"What is the patient's age, gender…"），本地裁判给 2/5 看起来合理。
  - 授权后要先在官方裁判下复核，并试一次 `doctor_r1_policy.txt` harness。
- **thinking 关的 Qwen3-8B 从不主动结束问诊**（10/10 问满 10 问）。thinking 开的成功例里，Qwen3-8B 有 3/5、Doctor-R1 有 4/8 提前说 "end consultation"。
- **存储**：每个冒烟运行目录 1.7–3 MB（保存完整消息）。按比例推算，全量 HealthBench main 约 0.7 GB，MAQuE 约 0.5 GB；需要时可用 `log_messages: false` 关掉消息记录。

### 补跑：thinking 开 + 推荐采样，以及只评分的重评

设置：

- 脚本 `hbench/scripts/smoke_followup.sh`。
- 代码哈希 `9fe967fd…`。与上面的区别只有两处：只评分时允许配置里没有医生端点；summary 多了 `failure_reasons`。生成与评分逻辑没变。
- 医生改用模型卡推荐的 thinking 采样：temperature 0.6，top_p 0.95，top_k 20，min_p 0，max_tokens 8192，空回复最多重试 2 次。配置为 `doctor.qwen3-8b-think-sampled.yaml` 和 `doctor.doctor-r1-sampled.yaml`。
- 只跑了一个 seed。

| 医生 | 生成成功 / 失败 | accuracy | coverage | relevance | adherence | coherence | clarity | empathy | 平均提问数 | 问满 10 问 | 医生输出 token / 例 | 调用 / 例（医生 + 病人 + 诊断 + 裁判） | 墙钟 生成 / 评分 (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| Qwen3-8B thinking 开（推荐采样） | 10 / 0 | 0.400 | 0.226 | 0.857 | 0.860 | 0.760 | 0.760 | 0.400 | 8.2 | 1 / 10 | 6,851 | 9.2 + 24.6 + 1.0 + 10.6 = 45.4 | 170 / 19 |
| Doctor-R1（推荐采样） | 10 / 0 | 0.700 | 0.220 | 0.910 | 0.620 | 0.480 | 0.640 | 0.360 | 9.2 | 7 / 10 | 7,125 | 10.2 + 27.6 + 1.0 + 10.6 = 49.4 | 172 / 19 |

| 医生 | 生成成功 / 失败 | 分数（± bootstrap std） | 医生输出 token / 例 | 回复字符数 / 例 | 评分器调用 / 例 | 墙钟 生成 / 评分 (s) |
|---|---|---:|---:|---:|---:|---|
| Qwen3-8B thinking 开（推荐采样） | 20 / 0 | 0.619 ± 0.039 | 1,315 | 3,268 | 12.90 | 33 / 30 |
| Doctor-R1（推荐采样） | 20 / 0 | 0.584 ± 0.049 | 1,376 | 3,462 | 12.90 | 42 / 30 |

结果：

- **死循环消失**。20 段 MAQuE 对话（194 次医生调用）和 40 个 HealthBench 回复都没有失败，也没有用到空回复重试。单轮最长 3,464 token（Doctor-R1）。
- **采样带来的波动和模型差异一样大**。同一模型换成采样后，HealthBench 分数变化：
  - Qwen3-8B：0.565 → 0.619；
  - Doctor-R1：0.663 → 0.584。

  20 例单 seed 的差异看不出模型高低，正式比较需要多 seed 或全量数据。
- **只评分的重评路径可用**：
  - HealthBench：用只含基础配置和本地评分器、没有医生端点的配置，加 `--stage grade --generations-from` 重评 Doctor-R1 的 20 个回复，得 0.665（原 0.663，评分器 temperature 0.5）。
  - MAQuE：重评 Qwen3-8B thinking 关的 10 段对话，只有 relevance（0.60 → 0.61）和 adherence（0.60 → 0.58）有微小变化（temperature 0，vLLM 批处理不完全确定）。
  - 换成官方裁判时也是同样的命令，只换裁判配置文件。

## 官方配置下每个样例的调用次数（由代码与数据数出，`python -m hbench callcount`）

**HealthBench**（simple-evals：评分器 `gpt-4.1-2025-04-14`，每条 rubric 一次调用，JSON 解析失败另加重试）：

| 子集 | 样例数 | 医生调用 / 例 | 评分器调用 / 例（均值） | 评分器调用总数 |
|---|---:|---:|---:|---:|
| main（oss_eval） | 5,000 | 1 | 11.45 | 57,237 |
| hard | 1,000 | 1 | 11.85 | 11,846 |
| consensus | 3,671 | 1 | 2.19 | 8,053 |

**MAQuE**（config.cfg：病人与裁判 `gpt-4o-mini`，诊断 `gpt-5`，最多 10 问，`patient_emotion`）：

| 角色 | 每例调用 | 依据 |
|---|---|---|
| 医生（本地） | 提问数 + 1，最多 11 | 每轮一问；10 问后再调一次判断是否截断 |
| 病人 | 每问 3 次，最多 30 | 情绪更新、挑选事实、生成回答 |
| 诊断 | 1 | 从问答记录里选一个候选诊断，精确匹配 |
| 裁判 | 2 × 分块数 + 4，平均 11.41 | coverage 与 relevance 按原子事实递归二分到每块不超过 10 条（平均 27.1 条事实），另加 adherence、coherence、clarity、empathy 各 1 次 |

即每例最多约 42.4 次 OpenAI 调用（30 + 1 + 11.41），全量 2,880 例最多约 12.2 万次；加上医生最多约 53.4 次。冒烟实测与此一致：Qwen3-8B thinking 关那组（前 10 例，全部问满 10 问）每例医生 11.0、病人 30.0、诊断 1.0、裁判 10.6 次；HealthBench 20 例每例评分 12.9 次，等于 rubric 条数。

## 未决问题

1. **官方裁判还没授权**。本文分数全部来自本地 Qwen3-14B（关闭 thinking），和 GPT-4.1 / gpt-4o-mini / gpt-5 的官方分数不可比。授权后要设置 `OPENAI_API_KEY` 和 `HBENCH_ALLOW_REMOTE=1`，再换用 `*-official.yaml`：
   - HealthBench 可以用 `--stage grade --generations-from` 直接重评现有生成；
   - MAQuE 的病人也是 gpt-4o-mini，必须重新生成对话。
2. **MAQuE 官方配置用的是不带日期的 `gpt-4o-mini` 和 `gpt-5`**。正式运行前要选定快照并写进 `endpoints.openai.yaml`，例如 `gpt-4o-mini-2024-07-18`、`gpt-5-2025-08-07`。另外两点：
   - 上游对 gpt-5 也发 `temperature=0`。按 OpenAI 文档，推理模型只接受默认温度；hbench 的 `openai-gpt-5` 端点去掉了这个参数。
   - 上游怎么跑通 gpt-5 的，需要问作者或看 issue。
3. **thinking 协议要定，Qwen3-8B 和 Doctor-R1 都受影响**。thinking 开 + 贪心解码在多轮问诊里会死循环：MAQuE 10 例中失败 5 例和 2 例；推荐采样补跑后 0 失败（见上）。可选方案：
   - 两个模型都用推荐采样，需要多个 seed 估方差。这偏离了 Doctor-R1 论文的 temperature 0。
   - 贪心 + `presence_penalty`，没有试过。
   - 只用 thinking 关。Doctor-R1 是按 thinking 训练的，不适用。
4. **Doctor-R1 只能复现"去掉经验检索"版本**。测试时经验检索（jina-embeddings-v3 + bge-reranker-base，top-k 2）要用的经验库没有公开，所以对应论文消融里的 w/o experience：HealthBench Main 31.69 / Hard 16.97；完整版 36.29 / 18.73；Qwen3-8B 基座 25.13 / 12.08。论文前后不一致的地方：
   - HealthBench 样例数，App. I 写 200，C.1 写 500；
   - 专家病例数，30 与 31；
   - 相对与绝对百分比混用。

   todo.txt 已定"用公开权重自己重跑，不抄表"。正式比较前要固定样例集：全量，或写死的 id 列表。
5. **失败例怎么计分要定**。summary 的分数只算成功的例子。可选规则：
   - 失败按 0 分；
   - 失败按诊断错误计；
   - 换 seed 重试到成功。
6. **hbench 与上游行为的有意差异**（README 有完整列表）：
   - 不给 Qwen3 附加上游那个字面 `\no_think` 后缀（加在第一条消息末尾，通常是系统消息）。Qwen3 文档里的软开关是正斜杠 `/no_think`，上游的反斜杠写法是否生效没有验证；hbench 直接用 `enable_thinking` 控制，需要时可用 `first_message_suffix` 复现上游。
   - 上游 MAQuE 把 API 失败当 0 分，hbench 把该例记为失败，续跑时重做。裁判输出解析失败时仍按上游给分，但会留下记录：错误事件计入 `maque_parse_errors`，coverage / relevance 的重试次数在 details 的 `retry_count` 里。
   - 可见文本为空时 hbench 记为失败。上游 MAQuE 会把未闭合的 thinking 整段当问题发给病人。
   - simple-evals 对坏 JSON 评分、空回复都无限重试，hbench 最多重试 10 次。
   - MAQuE 用线程代替进程，病人的全局随机种子加锁，病人变体与上游一致。
7. **GPU 是共享的**。GPU 5–7 上同时有别人的作业，利用率 100%：
   - 8B 服务器 10 路并发只有约 500 token/s，墙钟时间随别人的负载变化；
   - 14B 启动后 GPU 5 只剩约 11 GiB 空闲。
   - 按冒烟的 10 路并发线性外推，全量 MAQuE（2,880 例）thinking 关约 4 小时，thinking 开约 15–20 小时。HealthBench main（5,000 例）约 3–5 小时。可以提高并发（KV cache 占用低于 20%），或再开副本。
8. **Doctor-R1 在 MAQuE 上用什么提示词要核对**。论文 empathy 93.80 与本地 0.35 差距太大（见上）。论文里同一套裁判给 GPT-5 医生的 empathy 只有 47.80，所以不像只是裁判偏松。可能的原因：
   - 论文的 MAQuE 运行用了别的医生提示词；
   - 论文用了经验检索。

   授权后先用官方裁判复跑这 10 例，并试 `doctor_r1_policy.txt`。
9. **Python 3.11 兼容**。MAQuE 用了 3.12 才支持的嵌套 f-string，已在 4 个复制文件里改写成输出相同的形式；没复制的 `doctor_rerank.py` 也有同样问题。
