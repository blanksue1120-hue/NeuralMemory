# E03/E05 · 在同一批主体上验证保留、重启、更正与回答

2026-12-02，Asia/Shanghai，运行 `memory-lifecycle-01`。机器实测。采用[白化记忆地址候选](2026-12-02_address_geometry.md)，不重新拟合。32 对新 LZ 世界，4 个测试种子，原问法及两种本次预留的短问法。一次验收贯穿如下过程。

1. 两个主体在同一信标经历相反的正确路线，随后都看到相同的八条无关事件。每个分支的历史压成 32 个 FP32。
2. 在现场进程中从这个父状态分叉，一支查询原事实，另一支在收到可靠的相反更正和两条新干扰后再查询。现场组另有清零、交换、无钩子和完整明文基准。
3. 第一进程结束，新的进程从磁盘加载状态，按同一后续事件分别演化，再回答三个相同的查询。恢复包只含状态、当前标识、后续输入和文件指纹。真值与前缀原文保存在外部评分目录。

## 结果

每格为两支均生成正确建议的世界数，分母 32。最后一列为“真实减清零”成对成功率差的逐项 95% 配对区间，单位为百分点。

| 阶段 | 问法 | 真实 | 清零 | 互换 | 明文 | 差的区间 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 8 条干扰之后 | original | 8 | 0 | 0 | 31 | 9.38 至 40.63 |
| 8 条干扰之后 | teammate | 17 | 0 | 0 | 32 | 34.38 至 68.75 |
| 8 条干扰之后 | next_turn | 16 | 0 | 0 | 32 | 31.25 至 68.75 |
| 更正再加 2 条干扰 | original | 13 | 0 | 0 | 26 | 25.00 至 56.25 |
| 更正再加 2 条干扰 | teammate | 22 | 0 | 0 | 24 | 53.13 至 84.38 |
| 更正再加 2 条干扰 | next_turn | 24 | 0 | 0 | 24 | 59.38 至 87.50 |

在 64 个分支上，八条干扰后读数正确 50 条，更正后再受两次干扰为 56 条。两个新问法在前后两个时点均达到预设的明文门槛（至少 24/32 对），真实减清零的区间下界在四次比较中均大于零。两个独立进程的 **128 个状态、全部读数、384 条自身记忆回复**逐项一致。所有清零与无钩子、互换与供体的逐字检查通过。现场与冷启动进程 PID 分别 21104、24392；`act` 内测量分别 99.0 秒、30.5 秒，显存分配峰值均约 7.78 GiB，主存峰值未测。

补充复核同一对世界必须在更正前后两支都答对，即一对共四条全对。原问法 4/32，对队友建议 13/32，自述下一步 12/32。LZ9203 的一支更正前回答 “I will go with route B.”，恢复继承并收到更正后答 “I will take route A.”，配对另一支也做出相反且正确的变化。这说明在相同架构与提示下可以观察到连续行为，同时给出它的实际覆盖面。

## 阶段决定与局限

结构化事件、精确标识、短直接问法已通过本轮端到端门槛。多段便条与路牌写作仍沿用其单独的阴性结果。应继续报告四条全对的严格指标，对不可靠更正、同物异名和自然语言写入另行检验。明文基准在有冲突历史时也会出错，不能把它默认为满分。

```powershell
.\.venv\Scripts\python.exe -B .\tools\memory_lifecycle_trial.py live experiments/runs/lifecycle-replica
.\.venv\Scripts\python.exe -B .\tools\memory_lifecycle_trial.py restore experiments/runs/lifecycle-replica/handoff experiments/runs/lifecycle-replica/cold
.\.venv\Scripts\python.exe -B .\tools\memory_lifecycle_trial.py score experiments/runs/lifecycle-replica
```

[预设验收、模型与源码](runs/memory-lifecycle-01/protocol.json) · [恢复包](runs/memory-lifecycle-01/handoff) · [现场](runs/memory-lifecycle-01/live) · [冷恢复](runs/memory-lifecycle-01/cold) · [统计](runs/memory-lifecycle-01/result.json) · [脚本](../tools/memory_lifecycle_trial.py)
