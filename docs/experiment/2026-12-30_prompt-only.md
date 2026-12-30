# 只写进提示够不够（GOAL.md 4.4 第 2 步）

状态：**方案已生成，还没打分**，要等评委过关。

- 病人：现有 40 位开发病人（调试 24 人、开发 16 人）。GOAL 里另外 40 位还没造，造好后补上。16 位开发病人的病历由 gpt-oss-20b 改写成第一人称的话（`python -m plan.cases dev`）。
- 每个规模两组：Untrained，Untrained + Manual（手册在 `plan/manual.py`）。每人每个评测种子（71103、71104、71105）两份方案，共 960 份。
- 采样：temperature .7，top_p .8，top_k 20，最多 1,500 token，关闭 thinking。
- 命令：`python -m plan.write qwen4b|qwen8b untrained|manual`；产物在 RAID `runs/plan/dev/`。

| | 词数中位数 | 超过 900 词 |
| --- | ---: | ---: |
| 4B Untrained | 668 | 3 / 240 |
| 4B + Manual | 824 | 68 / 240 |
| 8B Untrained | 809 | 39 / 240 |
| 8B + Manual | 819 | 54 / 240 |

超出 900 词的部分不给评委看（`plan.write.clip`）。
