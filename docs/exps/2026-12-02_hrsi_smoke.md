# hrsi 冒烟测试：L 栈上的完整迭代轮（2026-12-02）

目的：在试点 P2 之前，用极小样本把 `hrsi/` 的一轮流程（采集 → 反思 → 静态检查 → 筛选 → 确认 → 决定与版本记录）在 L 栈上跑通，并检查接受路径、断点续跑和经验库检索。冒烟结果不参与任何决定。

代码 `hrsi/`（harness.py、rollout.py、reflect.py、edits.py、gate.py、loop.py、`__main__.py`）· 入口 `bash hrsi/scripts/hrsi.sh` · 配置 `hrsi/configs/{maque,healthbench,smoke}.yaml` · 运行目录 RAID `runs/hrsi/smoke-*` · 日志 RAID `runs/hrsi/logs/smoke-*.log`

## 设置

- L 栈：医生与反思者 Qwen3-8B（GPU 1，端口 18811），患者、读取器、维度评委、HealthBench 评分 Qwen3-14B（GPU 3，端口 18813）。不调用任何 OpenAI 接口。
- 规模（`smoke.yaml`）：b = 3 例 × K = 2 次采集，N = 4 个编辑，筛选 6 例，确认 8 例，最多 2 轮，种子 6221。
- 离线自检 `python -m hrsi selftest` 22 项全过：H0 渲染与官方提示逐字相同；V1/V3/V5/V6 拒绝样例；V4 拦截校准集原文、放行反思池原文；W1 planner + W2 + W4 超过每轮 3 次调用被拒；单次调用编译；符号翻转检验在零假设下不过小、在平移后显著；BM25 检索。

## 结果

| 运行 | 轮 | 静态检查通过 | 筛选 | 确认 | 结果 |
|---|---|---|---|---|---|
| smoke-maque-s6221 | 1 | 4/4 | prompt_edit d = +0.180，p = 0.123 入围 | d = +0.053，p = 0.319；8 项护栏未过 | 拒绝 |
| | 2 | 3/4 | 无候选入围（最好 d = +0.025，p = 0.38） | — | 拒绝；r_max 冻结在 v000 |
| smoke-healthbench-s6221 | 1 | 2/4 | 无入围 | — | 拒绝 |
| | 2 | 3/4 | rule_add d = +0.094，p = 0.158 入围 | d = +0.092，p = 0.105 | 拒绝；冻结在 v000 |
| smoke-accept-healthbench-s6221（强制接受） | 1、2 | 4/4、4/4 | 强制选最好候选 | 强制接受 | v001、v002 写出；第二轮由新进程从文件续跑 |

- 两个 benchmark 共 256 次 rollout，基础设施失败 0，医生失败例 0。
- MAQuE 每次问诊医生约 9.6 次调用、约 8,000 个生成 token（含 thinking），患者约 23 次调用；反思一次约 8.4k 输入、0.8k 输出 token。
- 强制接受测试（脚本存于该运行目录 `smoke_accept.py`，替换 `gate.screen/confirm` 使其总是接受）：版本文件、`edits.jsonl`、`rounds.jsonl`、`budget.json` 正确；第二次启动时配置键一致，写入 `invocations.jsonl` 后从第 2 轮继续；规则 id 递增（R01、R02），接受时写入 confirm d 与 p。
- 经验库：MAQuE 第 1 轮的 bank_refresh 候选从 2 次最好的 rollout 得到 13 条（V4 全部通过），离线保存、重载哈希一致，同科室病例的检索结果正确渲染进系统提示。

## 发现的问题与处理

1. **V3 误拦 “bullet points”。** HealthBench 反思者两次提出“用 3–5 个 bullet points”的格式规则，被禁词 points 拦下。这是排版用语，与评分无关，改为把 “bullet points / bullet-points” 视为 “bullets” 后再查禁词。
2. **V4 拦掉 HealthBench 的全部经验条目。** 2/2 条被拒，原因是长回复与非反思池文本共享 ≥3 个常见 8-gram，例如 “better to err on the side of caution”、“here are some steps you can take to”。经验条目是医生自己的回复，不是反思者的编辑，改为只按 12-gram 判（任何共享 12-gram 即拒）；反思者的编辑仍用 GOAL §3.2 的完整标准（任一 12-gram 或 ≥3 个 8-gram）。修复后同一轮的 2 条均通过。
3. 两处修改都写入协议的偏离记录（`runs/hrsi/protocol_v1.json` 与 `amendments.jsonl`）。

## 说明

- 冒烟测试时 MAQuE 效用仍是 GOAL §2.5 的 ½ p_L + ½ cov_sel，反思提示为第 1 版（sha256 `0d9a558c…`）。试点决定 D1 之后改为 u = cov_sel，见 [2026-12-02_hrsi_pilot.md](2026-12-02_hrsi_pilot.md)。
- 实时单例检查（RAID `runs/hrsi/smoke-live/`）：H0 下 MAQuE 3 例、HealthBench 4 例，各项字段齐全。
