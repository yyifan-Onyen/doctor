# 研究工作入口

先读 [研究目标](../.agent/GOAL.md) 和 [当前进度](progress.md)，其余内容按任务读取。

| 位置 | 用途 |
| --- | --- |
| [GOAL.md](../.agent/GOAL.md) | 研究目标、方法与实验规划 |
| [SURVEY.md](../.agent/SURVEY.md) | 相关工作与来源 |
| [progress.md](progress.md) | 当前状态与下一步 |
| [environment.md](environment.md) | 机器、两个 conda 环境（doctor-rsi / doctor-rsi-sft）、存储位置与论文 PDF 编译 |
| [exps/](exps/) | 每个日期/run 一篇的实验报告 |
| [paper/naacl/](paper/naacl/README.md) | 论文 LaTeX 源码、结果表、图和制图脚本 |
| [paper/acl_hrsi/](paper/acl_hrsi/README.md) | harness RSI 方向（2026-12-02 起）的论文；主表由 `make main` 从封存的测试运行生成，最新结果见 [exps/2026-12-05_main_table_stackA.md](exps/2026-12-05_main_table_stackA.md) |

原始数据、冻结协议、日志、模型和运行产物保存在医生项目的 RAID 目录，见 [AGENTS.md](../.agent/AGENTS.md)。
`progress.md` 只保留当前状态与下一步，详细结果写入对应 run 报告。

**tmux：先检查并复用允许使用的空闲 pane；没有空闲 pane 才新建 window，没有可用 session 才新建 session。**

项目说明见[根目录 README](../README.md)。项目根目录为 `/home/local/PARTNERS/yz646/virtual_clinic/digital_doctor`，编辑器直接打开该目录。
仓库根的 `.claude` 是指向 `.agent` 的相对软链接，只维护 `.agent` 这一份。Claude Code 若写入 `.claude/settings.local.json` 等文件，会落到 `.agent/` 顶层，出现时需要整理。
旧路径与内容哈希见 [path-migrations.json](path-migrations.json)，工作区拆分记录见 [separation.json](separation.json)。
