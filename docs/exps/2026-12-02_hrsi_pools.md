# hrsi-pools-v1：harness RSI 的迭代池细分（2026-12-02 冻结）

目的：按 GOAL §2.2，在任何学习运行之前，把 `hbench-split-v1` 的迭代池（train + val）切成反思池、筛选池、确认池、校准集和隔离清单，并为 §3.2 的 V4 静态检查生成 n-gram 哈希表。

脚本 [hbench/pools_v1.py](../../hbench/pools_v1.py)（sha256 `74719c43…`）· 输出 RAID `data/hrsi-pools-v1/`（全部只读 0444）· 冻结时间 2026-12-02 21:50:07 ET（`CREATED`）· `SHA256SUMS` 本身的 sha256 `147b870b…` · 复核 `python -m hbench.pools_v1 --verify`（通过）

## 做法

- 随机源 `random.Random("20261202:pools:<label>")`，复用 `split_v1.stratified_sample`（最大余数法），MAQuE 按来源 × 科室分层，HealthBench 按主题分层。
- 校准集直接取 split v1 的 `pilot`（MAQuE 100，HealthBench 200），不重抽。
- 隔离清单重新计算（答案与候选集合都与某测试病例相同的迭代池病例），结果与 GOAL 记录的 4 例一致：613→592、1945→1111、1745→720、2749→2644。HealthBench 无隔离。
- 每个种子（6221、1731、9083）各写一份确认池的固定顺序 `<bench>_conf_order_s<seed>.ids`，每轮按顺序取新的一批。
- GEPA 的 valset（MAQuE 150 / HealthBench 300）从筛选池中抽，`gepa_val ⊂ scr`。
- V4 哈希表 `<bench>_ngram{8,12}.npy`：对反思池以外所有迭代池与测试集条目的文本（MAQuE：task、choices、information、原子事实；HealthBench：prompt 各条消息、rubric 条目、ideal completions）取小写 `[a-z0-9]+` 词的 8-gram 与 12-gram，blake2b-64 哈希，再去掉在反思池文本里也出现的 n-gram（反思者能合法看到的文字不算泄漏）。

## 结果

| 池 | MAQuE | HealthBench |
|---|---:|---:|
| 反思池 ref（train） | 400 | 600 |
| 筛选池 scr（train） | 376 | 600 |
| 确认池 conf | 1,083（train 400 + val 683） | 1,600（train 600 + val 1,000） |
| 校准集 calib（= pilot） | 100 | 200 |
| 隔离 | 4 | 0 |
| GEPA valset（⊂ scr） | 150 | 300 |

- V4 屏蔽的 n-gram：MAQuE 8-gram 355,559、12-gram 323,212；HealthBench 8-gram 1,141,217、12-gram 956,111。因同时出现在反思池而放行的：MAQuE 2,021 / 526，HealthBench 6,760 / 5,146。
- `--verify` 核对：各池大小；池与池、池与测试集无交集；各池加隔离恰好覆盖 train + val；calib = pilot；`gepa_val ⊂ scr`；确认池顺序是确认池的排列；隔离病例不在任何池中。生成用时 7.7 秒。
- 迭代池内部另有 7 组“同题病例”（答案与候选集合相同），都不涉及测试集，按设计保留并记在 `POOLS.json`：(17, 1017) conf/conf、(383, 1446) ref/scr、(564, 2241) ref/ref、(691, 1000) conf/ref、(784, 1257) conf/conf、(1316, 2502) conf/conf、(2221, 2245) calib/conf。其中跨池的 3 组意味着反思者见过的病例在筛选、确认或校准里有一个同题版本；影响很小（各 1 例），只在此记录。

## 说明

- V4 的“减去反思池 n-gram”是对 GOAL §3.2 的具体化：GOAL 只说编辑不得包含非反思池条目的文本片段，反思池文本本来就给反思者看，同一短语出现在两边时不应拦截。此条写入 `runs/hrsi/amendments.jsonl`（澄清类）。
