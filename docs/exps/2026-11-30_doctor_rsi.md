# DoctorRSI 实验结果 · 2026-11-30

冻结主测覆盖 12 个留出活动情境、48 个合成问诊任务。普通输入下，原始 Qwen3-4B 得 4.69/10，两轮 RSI 得 8.04/10。两者在共同可判任务上的配对提升为 +3.40，按活动情境自举的 95% 区间为 [+2.77, +3.94]。等预算一次性 SFT 得 7.98/10，两轮相对一次性的配对差值为 −0.04 [−1.00, +1.00]。证据支持训练后的医生在这项任务上优于原始医生，两轮更新的独立优势尚未确立。

## 主表

| 方法 | 留出均分 / 10 | 95% 区间 | 可判 / 分配 |
|---|---:|---:|---:|
| 原始 4B | 4.69 | [4.31, 5.10] | 48/48 |
| 一次性 SFT | 7.98 | [7.25, 8.62] | 48/48 |
| 第一轮 RSI | 8.08 | [7.54, 8.58] | 46/48 |
| 第二轮 RSI | 8.04 | [7.60, 8.54] | 46/48 |
| 第三轮 RSI，等量重采 | 8.08 | [7.59, 8.56] | 47/48 |
| 第三轮 RSI，反馈修订 | 7.92 | [7.44, 8.42] | 48/48 |
| 原始 4B 加技能提示 | 8.96 | [8.60, 9.27] | 48/48 |
| 一次性 SFT 加技能提示 | 8.44 | [7.96, 8.88] | 48/48 |
| 第二轮 RSI 加技能提示 | 7.47 | [6.87, 8.04] | 47/48 |
| 原始 20B 医生参照 | 5.76 | [5.18, 6.42] | 47/48 |

前两轮和一次性训练在实验开始前固定。第三轮是根据开发集错误设计的追加实验，登记其训练数据、对照、预算和分析后才评阅其测试结果。20B 医生采用贪心 final-channel 生成，它与患者分支判定和盲评使用同一基础模型、不同上下文。不同基础模型各自承担了哪些角色，应随分数一起解读。[主表 CSV](/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/doctor-interview-v1/main-table.csv) · [逐维得分](/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/doctor-interview-v1/test-dimensions.csv) · [配对差值与缺失界限](/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/doctor-interview-v1/test-paired.csv)

## 为什么重建 benchmark

旧版默认的 24 个起点来自按 Ours 历史结果挑选的 3 位患者，旧技能库的归纳过程也用过测试患者。新 benchmark 全部采用单独编写的合成活动。训练 12 个、开发 4 个和主测试 12 个活动互不交叉。每个活动构造两对反事实任务：开场、患者新动作和请求相同，动作背后的目的分别是消除疑虑和处理普通事务。另写 8 个新活动作为措辞迁移复核。测试清单和评分规则在训练前冻结。[冻结协议](/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/doctor-interview-v1/protocol.json) · [病例构造](../../drsi/benchmark.py)

每段问诊由医生回复三次。前两次提问触发标准化患者披露动作或目的，各占 2 分。第三次回复由 20B 按公开证据评价对行为功能的理解、对患者请求的回应、协作与自主性，每项 0–2 分。评分器须引用末轮医生原话。生成或评分失效的样本保留在分母。均分先在活动内平均，再等权汇总；区间重采样 5,000 次。配对差值只使用同一任务在两种方法下均可判的结果，因此它与两行均分直接相减可能不同。[评测实现](../../drsi/interview.py)

初版评委把两条动机相反的解释都给了高分。改用 20B 的推理模式并明确逐条对照患者证据后，冻结版在 8/8 个路由校准题上正确。两条符合原话的完整会谈分别得 8 和 10；保留成功问出两条事实的历史、仅把结尾换成相反解释、空泛鼓励或强行布置作业，六项对照均得 4。四分来自已完成的问诊行为。初版开发试跑 raw 为 4.88，修订后的混排开发试跑为 4.56，冻结后独立组批的开发正式值为 4.00；本机重复生成与盲评存在批次波动。[校准原始输出](/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/doctor-interview-v1/calibration.json) · [开发集结果](/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/doctor-interview-v1/dev-main.csv)

## 训练与迭代

1. 每轮 48 项训练任务，每项采三条完整问诊，以匿名机器评分选择一条。普通候选和附技能提示的候选都由 4B 生成。训练时仅输入公开对话和普通医生提示，所有患者 token 屏蔽损失。第一批入选均分 9.40，48 条中 2 条来自普通提示；第二轮由第一轮模型重新采集，入选均分 9.29，18 条来自普通提示。
2. 使用 LlamaFactory 对 Qwen3-4B-Instruct-2507 做 LoRA SFT，rank 16、学习率 0.0002。每批每遍精确监督 3,072 个完整医生回复 token，训练四遍。两轮 RSI 和一次性 SFT 各有 288 条候选问诊、96 条入选问诊、48 次更新和 24,576 个监督 token 展示。一次性对照的第二批由原始 4B 采集。
3. 开发集上，第二轮已能问出信息，仍有医生在患者要求解释时复问已知目的。第三轮从 R2 采集新的 48 个训练任务，固定每段问诊的前两轮和末次患者请求。反馈组基于草稿和缺失评分项重写两次，对照组直接重采两次，两组都在含原稿的三个候选中取优。每组在 R2 基础上增加 24 步、12,288 个监督 token 展示。原草稿均分 8.50；反馈组替换 11/48 条并选到 8.92 分，重采组替换 21/48 条并选到 9.27 分。第三轮主测中，反馈减等量重采的配对差值为 -0.19 [-0.94, 0.56]。[第三轮配对结果](/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/doctor-interview-v1/revision-summary.json)

普通输入 RSI 的 checkpoint 选择规则只读取开发集，缺失按 0 用于选点。四个候选的开发选择分为 第一轮 RSI 6.75, 第二轮 RSI 8.00, 第三轮 RSI，反馈修订 7.94, 第三轮 RSI，等量重采 8.06，选中**第三轮 RSI，等量重采**。权重和文件哈希已登记。[选点记录](/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/doctor-interview-v1/selected.json) · [LoRA adapter](/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/checkpoints/doctor-interview-v1/r3-resample-h3975542/adapter)

## 新措辞与反事实核验

8 个单独编写开场与请求的新活动共 16 项。raw 为 4.50 [3.75, 5.25]，一次性 SFT 为 6.75 [4.81, 8.31]，第二轮 RSI 为 7.88 [6.69, 8.94]。第三轮反馈组为 7.94 [6.88, 8.94]，其等量重采对照为 8.12 [7.25, 9.12]。该复核检验同一种访谈任务在新情境和新措辞下的表现。[迁移复核](/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/doctor-interview-v1/transfer-summary.json)

在主测试的 24 对同开场任务中，只向机器读者提供医生最后一句、动作和两种备选目的，让它选择、或声明无法区分。要求同一对的两条回复都体现正确目的时，raw 为 0/24，一次性 SFT 为 6/24，第一轮 RSI 为 9/24，第二轮为 5/24，原始 4B 加提示为 8/24。第二轮在主表共同可判子集上，两项询问行为均为 2.00/2；即使成功问出事实，也常未在最终回应里体现两种动机的区别。[末轮独立读取结果](/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/doctor-interview-v1/purpose-summary.json)

## 证据范围与复现

最佳提示对照已达到 8.96/10。训练的收益应与普通输入 raw 及相同提示的对照分别解释。评委与路由器共用一套 20B 权重，病例是脚本化的三次回复问诊，尚无独立临床人员盲评。主表区间反映给定权重和评委下的活动抽样变动，优化器只用一个种子。不能据此推断真实疗效或跨任务的 RSI 优势。

在医生仓库执行 `.venv/bin/python -m drsi --run doctor-interview-v1`。RSI 代码、模型副本、训练和输出均使用医生项目路径，本次使用物理 GPU 0–3。原始权重、训练框架版本和环境均已记录。第三轮恢复过程中修正了一处 JSON 列表与 Python 元组的比较，保存了原始注册和代码，逐字段核验科研配置相同。[运行说明](../../drsi/README.md) · [运行目录](/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/doctor-interview-v1) · [环境与来源](/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/doctor-interview-v1/environment.json) · [原第三轮登记](/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/doctor-interview-v1/revision-protocol.json) · [兼容修订登记](/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/doctor-interview-v1/revision-protocol-v2.json)

后续按配对任务分解了 3.40 分的来源，并重训相同起点与预算的第二轮消融。新活动、末句错配盲评、脚本对照和训练种子复核见[消融实验](2026-11-30_doctor_rsi_ablations.md)。
