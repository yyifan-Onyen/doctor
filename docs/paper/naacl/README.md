# DoctorRSI

论文主文件为 [Doctor_RSI.tex](Doctor_RSI.tex)，编译后可阅读 [DoctorRSI 论文 PDF](Doctor_RSI.pdf)。目录和排版约定与参考论文 `virtual_clinic/paper/`（ACL 模板）一致：主文件集中放宏包和自定义命令（`\hlfirst`、`\hlsecond` 标出最优和次优，作者批注命令），正文按章节拆成 `contents/00_abstract` 到 `contents/10_appendix`，每张表一个 `tables/*.tex`，每张图一个 `figures/*.pdf`（文本型图为 `figures/*.tex`），文献库为 [acl_bibtex.bib](acl_bibtex.bib)。

从仓库根目录编译（Tectonic 0.17.0，脚本可从任意目录调用，附加选项传给 Tectonic）：

```bash
bash docs/paper/naacl/compile.sh
```

## 目录

```text
Doctor_RSI.tex            主文件：宏包、自定义命令、\input contents/00–10、\bibliography{acl_bibtex}
compile.sh                tectonic -X compile --keep-logs Doctor_RSI.tex
acl.sty acl_natbib.bst    ACL 样式
acl_bibtex.bib            文献库
contents/                 00_abstract 01_introduction 02_related_work 03_preliminaries 04_method
                          05_experiments 06_conclusion 07_limitations 08_ethical_considerations
                          09_acknowledgments（评审版不编译） 10_appendix
tables/                   每张表一个文件（booktabs、\footnotesize、标题在表上方）
figures/                  每张图一个 PDF；prompt_templates.tex、case_studies.tex、paired_interview_example.tex
results/qwen3/            主研究的逐项结果 CSV（means、contrasts、by_seed、dev_curve、costs、legacy）
results/*.csv, *.json     早期自由问诊研究的汇总（附录 G 的表和图由此生成；docs/exps 的报告也链接这些文件）
scripts/                  生成表、图、提示模板和案例的脚本
docs/                     outline.md（正文大纲）、notation.md（记号表）、citation.md（参考文献说明）
archive/                  不再进入正文的 2507 版脚本、旧行格式表、PNG 预览和改版前的正文
```

章节对应：`03_preliminaries` 是 “Paired Interviews with Exact Scoring”；`05_experiments` 依次为 Experimental Setup、Main Results、Ablation Studies、Behavior Analysis、Training Cost；附录 A–G 为配对任务的控制、提示模板、实验参数、基线细节、补充结果、案例和早期自由问诊研究。

## 表和图的来源

| 文件 | 生成方式 |
|---|---|
| `tables/main_results.tex`、`method_ablations.tex`、`inference_references.tex`、`decision_breakdown.tex`、`free_interview_transfer.tex` | `scripts/export_qwen3_results.py`，从医生 RAID 的逐例记录重算（只读），同时写 `results/<study>/*.csv` |
| `figures/development_score_versus_update.pdf` | `scripts/build_qwen3_figures.py`，读 `results/<study>/dev_curve.csv` |
| `tables/free_interview_results.tex`、`free_interview_ablations.tex`，`figures/rsi_score_audit.pdf`、`rsi_training_ablation.pdf`、`rsi_collector_seeds.pdf` | `scripts/build_rsi_figures.py`，读 `results/` 下早期自由问诊研究的汇总（图名保留旧名，因为实验报告链接它们） |
| `figures/prompt_templates.tex` | `scripts/build_prompts.py`，直接导入 `drsi/grounded/` 中的提示常量和消息构造函数，逐字复制（只读，不写字节码） |
| `figures/case_studies.tex` | `scripts/build_case_study.py <run> <record> <pair>`，读一条评测记录中的一对测试病例 |
| `tables/training_parameters.tex` | 静态，已按新协议（r4）填写；1.7B 的 GRPO 预算待定（表中为 TBD） |
| `figures/paired_interview_example.tex` | 静态，手写的一对训练病例示例 |

主表和消融表的训练方法写作三种子均值 $x_{\pm s}$（$s$ 为种子间样本标准差），每个规模每列的最优和次优分别用 `\hlfirst`、`\hlsecond` 标出。区间、配对差和活动等权平均的计算与原脚本相同，`--study qwen3` 重算出的 `means.csv`、`contrasts.csv`、`dev_curve.csv`、`costs.csv`、`legacy.csv` 与改版前逐字节一致。

## 重算当前稿件（qwen3 运行）

`export_qwen3_results.py` 和 `build_case_study.py`、`build_prompts.py` 只用标准库；画图需要 matplotlib，runtime 环境没有，画图用 doctor 环境运行。

```bash
PY=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/envs/runtime/bin/python
MPL=/raid/home/CAMCA/yz646/conda-envs/doctor/bin/python
$PY  docs/paper/naacl/scripts/export_qwen3_results.py                 # 默认 --study qwen3
$MPL docs/paper/naacl/scripts/build_qwen3_figures.py                  # 默认 --study qwen3
$MPL docs/paper/naacl/scripts/build_rsi_figures.py                    # 附录 G 的表和图
$PY  docs/paper/naacl/scripts/build_prompts.py
$PY  docs/paper/naacl/scripts/build_case_study.py grounded-qwen3-4b s6221-on-r8 test-01-w0-p05
bash docs/paper/naacl/compile.sh
```

## 换成新参数的 r4 运行

新运行为 `grounded-r4-<size>`、`grpo-r4-<size>`、`grounded-r4-4b-{random,nofilter,plain}`、`legacy-r4-<size>`，4 轮、每轮 10 次更新。脚本按 `--study r4` 读取这些运行名，记录名为 `s<seed>-on-r4`、`s<seed>-static-r4`、`s<seed>-once`、`s<seed>-grpo`，开发集为 `s<seed>-on-r<k>`、`s<seed>-grpo-r<k>`；开发曲线的横轴按每轮 10 次更新换算。按协议测试集只评测各方法最后一轮，所以消融表默认不列中间轮次（需要时加 `--checkpoint-rounds 1 2 3`）。运行名模板、轮数和每轮更新数都可在命令行覆盖（`--main-run`、`--grpo-run`、`--variant-run`、`--legacy-run`、`--rounds`、`--updates-per-round`），也可以改脚本顶部的 `DEFAULT_STUDY`。缺少的记录在表中显示为 `--`，所以运行未完成时也可以先生成。

```bash
$PY  docs/paper/naacl/scripts/export_qwen3_results.py --study r4       # 写 tables/*.tex 与 results/r4/*.csv
$MPL docs/paper/naacl/scripts/build_qwen3_figures.py --study r4
$PY  docs/paper/naacl/scripts/build_case_study.py grounded-r4-4b s6221-on-r4 --list --where identical-decision
$PY  docs/paper/naacl/scripts/build_case_study.py grounded-r4-4b s6221-on-r4 <pair id>
bash docs/paper/naacl/compile.sh
```

重算后还需手动更新：正文中的结果数字和结果句子（`contents/00_abstract`、`01_introduction`、`05_experiments`、`06_conclusion`、`07_limitations`），方法和设置中的旧协议数字（每轮 1,280 条、5 次更新、$R=8$、$\theta_8$、开发集每 5 次更新），开发曲线图注，表注中 1.7B GRPO 预算的说明（`export_qwen3_results.py` 中 `capped_grpo_1p7b`），以及 `tables/training_parameters.tex` 中的 TBD。`docs/outline.md` 的方法和设置各点已按新协议撰写。

## archive/

`archive/` 原样保存不再进入正文的材料，未删除任何文件：2507 版大批量运行的脚本（`export_grounded_results.py`、`build_grounded_figures.py`、`verify_grounded.py`，所读的 `results/grounded/` 已不在本目录），旧的行格式表（`results/qwen3/*_rows.tex`、`results/rsi_*_rows.tex`），PNG 预览和旧名开发曲线（`qwen3_dev_curve.pdf`），以及改版前的主文件和 `contents/` 各文件。
