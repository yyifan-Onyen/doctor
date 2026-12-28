# Digital Doctor 新证据与最后一个问题

[分步合并](pooling.md) · [责任研究核对](responsible.md) · [评审的生成方式](channel.md) · [精简审稿版](../../paper/revisit/LastQuestion-review.pdf) · [完整稿](../../paper/revisit/LastQuestion.pdf) · [TeX](../../paper/revisit/paper.tex) · [逐轮日志和方案](protocol.md) · [首轮复核](review-1.md) · [第二轮审稿](review-2.md) · [第三轮审稿](review-3.md) · [第四轮审稿](review-4.md) · [公开规则对话](sharc.md) · [追问后的回忆判断](recall.md) · [人工盲读计划](readers.md) · [按需读取](order.md) · [总结与排序](closing.md)

这是一轮独立的合成访谈研究。场景考查医生式访谈中的有限提问、根据证据停问和有依据的总结。模型没有接触真实患者。材料以日常事件为主，不能支持疾病诊断、治疗效果或患者安全方面的结论。两个尺寸的封存检查都已通过。正文现以未参与开发的 1,024 个来源为准。

## 主要结论

整组排序相对逐题排序的四题全对率变化为 4B +18.10 点和 8B −10.16 点。4B 同时满足显著性、完整访谈和无依据断言三项条件，8B 三项均未达到。独立的词窗读者分别为 92.02% 和 92.58%。测试归档 `runs/rev27/replication/test/62abf5d5dfcb0b7f35d6beb9a41fcb425291142ebb1880e1c370b7082f786aeb/LastQuestion-analysis.zip` 已在单独目录复算。所有结果限定在合成任务与对应评估口径内。

另做了[精确的排序敏感性分析](closing.md)。固定三个种子的首步决定，允许任意共用总结函数，整组排序优势在 4B 至少为 2.15 点，在 8B 仍至少落后 1.04 点。这个样本内结论利用了 256 个无须再问的来源。

对独立读者的评审方式另做了[两种选项顺序的复查](channel.md)。在 512 道题上，预填最终答案通道的读者有 13 道在两种顺序都选对，正常生成有 455 道。所有依靠这一读者的开放式评审须注明解码条件。

## 对应的实验

| 研究问题 | 代码入口和核对点 |
|---|---|
| 开场白或词袋能否解题 | `revisit.make`、`lineage`、`orbit` 记录生成方式、复用及交叉变化。原四题属性和 16 题压力测试按相同来源配对。 |
| 配对反馈能否选出更好的编辑 | `search`、`screen`、`validation` 和 `stability`。两个排序器在首轮看到相同输入和单题反馈，之后各自演化。配对标签可由原文反推，所以解释限定为对排序目标的干预。 |
| 怎样读证据最有效 | `policy`、`margins`、`aggregate` 和 `local_vote` 分离局部命名、解析、上下文表示和训练目标。`live_vote` 检查提前退出后是否仍给出同一决定。 |
| 何时联合分和单题分相反 | `attribution`、`coupling`、`square` 和 `sensitivity` 分解错误位置、抵消和病例抽样。 |
| 追问和总结能否联起来 | `closing`、`closure_chain`、`transfer`、`panel_result`。按实际提问对象计入路径错误。`human` 单独准备真人盲评材料。 |
| 方法比较是否公平 | `measure`、`expenditure`、`rankings`、`upper_gap`。每个方法每种子最多 32,768 次评分。预算相同不代表 GPU 时间、人工结构知识或推理成本相同。 |

每个模型有 21 个正式参数更新对照。SFT 和 GRPO 各 9 次，PPO 3 次。每次 128 步。还包括冻结模型、手写规则、检索、提示和流程优化。主要检验是同一模型尺寸内三种子配对编辑排序减单题排序。开发探索中表现较好的局部词窗是另一组实验，不能替换这个检验。只有显著性、全程方向和无依据断言的增幅上界同时达标时，该尺寸才支持项目的主要假设。

## 从已保存记录检查

从医生仓库根目录执行。只读状态检查在 CPU 上运行，显示开发列、训练文件和正式测试收据的数量。`--verify` 对照适配器、行数及已存在的最终收据。它不会解封测试、启动模型或生成测试成绩。`--details` 会列出仍缺的文件。

```bash
source revisit/device.sh 4
export CUDA_VISIBLE_DEVICES=""
"$PY" -m revisit.inventory --verify
"$PY" -m revisit.inventory --details
```

本项目的 RAID 根为 `$DRSI_ROOT`。`runs/rev27` 存放先导、源材料、观察记录、排版和复核包。正式产物在 `runs/scope27`。`registry/seal-{4,8}.json` 固定代码、开发选择、适配器、解码模式和每列的预期来源。`registry/complete-{4,8}.json` 需要全部主任务、交叉输入及无标记文本的列通过核对。`analysis/{dev,test}/{4,8}/primary.json` 按来源汇总。`human` 下只有材料时，不能声称有真人读者结论。

两组完成收据都存在并通过校验后，复算主要结果和验证已完成的词窗模型可使用下列命令。其他图表和补充实验的顺序、输入版本和摘要在[协议记录](protocol.md)。

```bash
"$PY" -m revisit.measure 4 8 --split test
"$PY" -m revisit.evidence_archive test --refit
```

复核包位于 `runs/rev27/replication/<split>/<sha256>/LastQuestion-analysis.zip`。在独立机器上解压，进入包根目录，使用 Python 3.11、NumPy 2.3.5、SciPy 1.17.1 运行 `python -I -B replay.py --refit`。它从记录的模型得分重放搜索、重新拟合词窗和复算配对估计，不能复现模型推理硬件。开发包和测试包在不同目录，具体分区以包内 README 为准。

## 稿件与审查

```bash
bash docs/paper/revisit/build.sh
"$PY" -m revisit.manuscript docs/paper/revisit/LastQuestion.pdf \
  docs/paper/acl_hrsi/HarnessRSI.pdf docs/paper/naacl/Doctor_RSI.pdf
```

审查程序解包到新的构建目录并验证排版、参考文献、匿名和字体。源包与机器检查记录在 `runs/rev27/typeset/audit/<sha256>/`。项目内部审读由同一研究助手完成。投稿前仍需研究者核实方法、数据使用条件、统计结论、作者贡献和 AI 披露。
