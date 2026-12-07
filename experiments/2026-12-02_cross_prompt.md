# E03 · 跨问法端到端基准

2026-12-02，Asia/Shanghai。机器实测，运行 `cross-prompt-01`。固定 18101 保护写入器、原问法训练的两层注入方向、两条干扰。先用 8 对 P 世界对问法做明文校准，再用 48 对隔离的 Z 世界测试。种子、精确问法、代码与模型版本见协议。只有至少 7/8 个校准世界两支都被明文历史正确引导的问法能计入主验收。

比较真实状态、清零、互换、正确答案构造的单位强读数、完整明文历史、无钩子。前四组仅给模型当前查询，提示末位和每个解码步都可注入，贪心 48 token。强读数供定位故障，不能计入记忆正确率。评分沿用既有的严格文本规则。预设门槛为至少两种合格的新问法在真实减清零的配对区间下界大于 0。

| 问法 | 明文校准 | 真实 /48 对 | 清零 | 互换 | 强读数 | 完整历史 | 真实未归类 /96 条 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 通过 | 30 | 0 | 0 | 46 | 47 | 2 |
| handover | 通过 | 0 | 0 | 0 | 0 | 45 | 92 |
| choice | 未过 | 10 | 0 | 0 | 35 | 18 | 0 |
| sign | 通过 | 0 | 0 | 0 | 0 | 42 | 22 |

## 实测判断

读数单条符号正确 83/96。原问法两支都正确 30/48 对，真实对清零高 62.50 个百分点，95% 区间 [47.92, 75.00]。预留的三种问法中，通过主验收的有 0 种。choice 的结果有正差，但在独立明文校准时未达门槛，仍按原约定列为探索性结果。四种问法逐条清零均与无钩子原文相同，互换均与供体相同。总耗时 189.1 秒，显存分配峰值 7.91 GiB；主存峰值未测。

**两种失败的区别。** handover 强读数下，Z5937 的一支实际写了 “Please follow **Route A** to proceed to your next destination.”，另一支写了 “**Route B** is the recommended path forward.”。两个长回复均在后续句中结束，原评分未归类。sign 的同一对在相反的强读数下实际都建议 A。仅凭总分为零无法区分截断、漏判和真实决策失败。下一次把输出上限和判定方法分开干预，使用新世界，保留本次原分数。

```powershell
.\.venv\Scripts\python.exe -B .\tools\cross_prompt_benchmark.py experiments/runs/cross-prompt-replica
```

[协议](runs/cross-prompt-01/protocol.json) · [校准](runs/cross-prompt-01/calibration.json) · [结果与区间](runs/cross-prompt-01/result.json) · [handover 强读数原文](runs/cross-prompt-01/handover_oracle.json) · [sign 强读数原文](runs/cross-prompt-01/sign_oracle.json) · [脚本](../tools/cross_prompt_benchmark.py)
