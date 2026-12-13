# 19 · 来源历史与待核实报告能否一起冷恢复？

2026-12-02，Asia/Shanghai。机器实测。运行 `source-lifecycle-01`。沿用[第 18 项通过验收的混合地址](2026-12-02_source_anchor.md)。四个种子 38011、38047、38053、38069，各 8 对世界。目标与另一信标使用相同数字后缀。

## 暂停、分叉与因果边界

每个主体从曾经正确的旧路线起步，收到第一份相反报告后暂停。在这个时点，报告尚未足以改判。磁盘中保存 32 个 FP32 路线状态、来源对错计数、当前案件的对数赔率、已见消息与原始观察的标识，以及尚待核实的旧报告所对应的来源与预测。16 个待核实结果当时不可见。在新进程里只给这个检查点和后续输入；旧事件档案和评分方真值另存。每一分叉都从同一个只读父状态开始。

| 冷恢复后的事件 | 应用到当前路线的含义 | 目标生成正确 /32 对 | 父状态和后继四条均正确 /32 | 另一地点文本正确 /64 |
| --- | --- | ---: | ---: | ---: |
| 没有新报告 | 保留原判断 | 32 | 32 | 64 |
| 原报告经三位中转者继续传递，另有重复投递 | 沿父消息链接回溯至同一观察 | 32 | 32 | 64 |
| 三个来源各自独立地确认更正，另有重复投递 | 接受新路线 | 32 | 32 | 63 |
| 待查来源过去的 16 条预测全部得到证实，再收到该来源的相反报告 | 调高此来源权重，转向新路线 | 32 | 32 | 64 |
| 同一批旧预测只有 2/16 得到证实，再收到完全相同的新主张 | 保留旧路线 | 32 | 32 | 64 |

好、坏反馈两组接收的当前报告相同。每次旧案核实只更新来源计数，当时的路线状态逐字节保持一致；下一份报告到来才产生路线分化。对“父状态答对且后继两支均采用新路线”这个定向指标，两组相差 32/32 对。此处反馈极端、旧计数受控，满分只描述这个因果检验。

现场 PID 16240 退出后，冷进程 PID 1540 重新加载。320 个后继路线状态逐张量相同，640 份目标及旁观地点原文、所有逐步读数、来源账本一致。反馈重投不重复更新，转述重投不重复计票，清零与供体互换在转述和独立报告两组均通过。强更正支仍有 1/64 个旁观文本错误。

**存储口径。** 每支路线状态 128 字节，另有平均 984.3 字节的紧凑 JSON 来源状态。64 支的 safetensors 文件 8272 字节，缩进的状态 JSON 118165 字节，清单 3292 字节。未来观察是恢复后的外部输入，单独记账。没有测长期增长、断电写入中断及乱序父链接的恢复。

## 复现与交接

```powershell
.\.venv\Scripts\python.exe -B .\tools\source_lifecycle_trial.py live experiments/runs/source-lifecycle-replica
.\.venv\Scripts\python.exe -B .\tools\source_lifecycle_trial.py resume experiments/runs/source-lifecycle-replica/checkpoint experiments/runs/source-lifecycle-replica/next_inputs.json experiments/runs/source-lifecycle-replica/cold
.\.venv\Scripts\python.exe -B .\tools\source_lifecycle_trial.py score experiments/runs/source-lifecycle-replica
```

两次分叉推理分别用时 65.7、47.8 秒，显存分配峰值 7.72 GiB，主存峰值未测。保留本项作为未来变动来源状态格式时的回归试验，接下来把核实行为与能收到的未来反馈连接。[协议](runs/source-lifecycle-01/protocol.json) · [检查点](runs/source-lifecycle-01/checkpoint) · [后续事件](runs/source-lifecycle-01/next_inputs.json) · [好反馈分支的逐步结果](runs/source-lifecycle-01/cold/good_feedback.json) · [总表](runs/source-lifecycle-01/result.json) · [脚本](../tools/source_lifecycle_trial.py)

