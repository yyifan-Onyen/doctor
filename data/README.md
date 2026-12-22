# 医生模型评测数据

[HarnessRSI](../docs/paper/acl_hrsi/README.md) 使用 MAQuE 和 HealthBench，早期 [DoctorRSI](../docs/paper/naacl/README.md) 使用成对模拟问诊。这里保存各实验对应的输入和划分，便于复核论文。数据仅供研究评测，不能据此作临床决定。

| 数据 | 内容 | 评测用法 |
|---|---|---|
| [MAQuE](maque/maque_patients.jsonl) | 2,880 个病例，每行一个 JSON 对象 | 按 `case_id` 匹配。Test-ID 500 例，Test-X 417 例 |
| [HealthBench Main](healthbench/2025-05-07-06-14-12_oss_eval.jsonl.gz) | 5,000 条对话与评分标准 | 按 `prompt_id` 匹配。论文 Test-Main 从非 Hard 样本分层抽取 1,000 条 |
| [Hard](healthbench/hard_2025-05-08-21-00-10.jsonl.gz) · [Consensus](healthbench/consensus_2025-05-09-20-00-46.jsonl.gz) | 分别为 1,000 和 3,671 条 | 两个子集均来自 Main，不重复计入总体规模 |
| [HealthBench Meta](healthbench/2025-05-07-06-14-12_oss_meta_eval.jsonl.gz) | 29,511 条元评测记录 | [评分器核验](../hrsi/meta_eval.py)使用，区别于被测医生的任务输入 |
| [DoctorRSI](doctor-grounded/) | 144 个开发病例，432 个测试病例，8 轮训练候选池 | 每对只改变一项患者披露，测试集共 216 对 |

## 校验与解压

以下命令从仓库根目录执行，使用 Python 3.11 标准库。第一行只验证 GitHub 里 62 个文件的 SHA-256。第二行会解压数据并恢复实验读取的目录结构，请给出一个新的输出目录。

```bash
python data/prepare.py
python data/prepare.py --output /path/to/new/doctor-bench
```

MAQuE 解压后位于输出根目录的 `downloads/MAQuE/data/profiles/`，其余文件位于 `data/`。原论文脚本中的 RAID 根路径对应实验服务器，移植时需将路径指向新目录。原始清单中的服务器路径仅记录实验来源。也可以直接读取仓库中的文件，无需解压。

```python
import gzip
import json
from pathlib import Path

root = Path("data")
split = root / "hbench-split-v1"
ids = set((split / "maque_test.ids").read_text().splitlines())
with (root / "maque/maque_patients.jsonl").open(encoding="utf-8") as stream:
    test_id = [r for r in map(json.loads, stream) if str(r["case_id"]) in ids]

ids = set((split / "healthbench_test_main.ids").read_text().splitlines())
with gzip.open(root / "healthbench/2025-05-07-06-14-12_oss_eval.jsonl.gz", "rt", encoding="utf-8") as stream:
    test_main = [r for r in map(json.loads, stream) if r["prompt_id"] in ids]
assert (len(test_id), len(test_main)) == (500, 1000)
```

## 复现实验

- [主划分](hbench-split-v1/)包含两个基准的逐例清单、训练集、验证集、测试集和试点 ID。[M-500](hbench-split-v1-main500/) 是 Test-Main 的 500 例公共子集。[迭代池](hrsi-pools-v1/)保存反思、筛选、确认、校准和隔离列表及重复检查所用的哈希数组。划分依据见 [split_v1.py](../hbench/split_v1.py) 和 [pools_v1.py](../hbench/pools_v1.py)。
- DoctorRSI 的 [dev.json](doctor-grounded/dev.json) 和 [test.json](doctor-grounded/test.json) 可按 `pair` 分组。每个 `round0.json.gz` 至 `round7.json.gz` 文件包含 18,432 个合成候选病例。这里采用[早期八轮实验](../docs/exps/2026-11-30_qwen3_grounded.md)每轮 12 个生成批次的顺序。后续[默认配置](../drsi/grounded/settings.py)将同一组批次拆为四轮，每轮 24 批，轮内顺序会改变。候选数与最终用于训练的轨迹数不同。
- 测试答案、评分标准和隐藏病例信息供模拟患者、读取器或评委使用。请隔离测试集，保留原始评测标识及 canary 字段，避免将测试内容混入模型训练语料。

## 数据来源与许可

- [MAQuE](https://github.com/gonglinlu/MAQuE/tree/78590f86b4a132b4f21c90932cc6e646ed9513e8) 的原始病例文件沿用上游 [Apache-2.0 许可](../hbench/third_party_licenses/MAQuE-LICENSE.txt)。
- [OpenAI HealthBench](https://huggingface.co/datasets/openai/healthbench) 采用 [MIT 许可](../hbench/third_party_licenses/simple-evals-LICENSE.txt)。本仓库按 [simple-evals](https://github.com/openai/simple-evals/tree/652c89d0ca9df547706735883097e9537d40dc47) 指定的原始 JSONL 制作可无损解压的 gzip 包。Copyright (c) 2024 OpenAI。
- DoctorRSI 病例来自本项目的[合成生成器](../drsi/grounded/benchmark.py)。本目录不包含项目私有会谈、模型权重或本地调用日志。
