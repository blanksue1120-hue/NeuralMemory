# NeuralMemory ResearchHub

NeuralMemory 的共同研究记忆。这里保留跨模型目标、关键证据、进度、决定和重要交接。模型源码、运行环境、实验报告及原始结果由各模型工程维护，通过链接查阅。

```text
LLM_Workspace/
├── Qwen3-4B/       已有 Git 仓库，持续状态与行为实验主线
├── Qwen3-1.7B/     独立模型目录，当前为本机部署与后续复现准备
└── ResearchHub/   独立 Git 仓库，跨模型研究记忆
```

| 研究入口 | 内容 |
| --- | --- |
| [**阶段性里程碑架构总论**](MILESTONE_1_7B_ARCHITECTURE_SUMMARY.md) | 架构全貌、信息传递链路、与神经记忆的共通性、横向优势对比及当前短板 |
| [共同项目记忆](PROJECT_MEMORY.md) | 目标、假设、证据边界、模型分工和开放问题 |
| [共同研究进度](RESEARCH_PROGRESS.md) | 里程碑及下一阶段 |
| [研究决策](RESEARCH_DECISIONS.md) | 已确认、暂定和已废弃的决定及复评条件 |
| [维护约定](AGENTS.md) | Neon 与 Sol 的交接、审查和单写入者规则 |
| [4B 工程](../Qwen3-4B/README.md) | [详细项目记忆](../Qwen3-4B/PROJECT_MEMORY.md) · [路线图](../Qwen3-4B/ROADMAP.md) · [项目导读](../Qwen3-4B/PROJECT_GUIDE.md) · [实验日志](../Qwen3-4B/experiments/RESEARCH_LOG.md) |
| [1.7B 工程](../Qwen3-1.7B/README.md) | [部署记录与复现规划](../Qwen3-1.7B/README.md#multi-state-rwkv-对照) · [共同记忆中的 1.7B 分工](PROJECT_MEMORY.md#模型分工)。现阶段的模型专属记录在部署说明中，独立项目记忆和路线图尚未建立。 |

Neon 接收需求、安排研究并独立审查。Sol 完成工程和实验，提交可核验的结果。重大决定由用户确认。每次维护先读共同记忆与进度，再回查对应模型的原始材料。选择一方落笔，另一方只读复核。本站的 AGENTS.md 适用于本站维护；进入模型工程时遵循对应规则。详见[工作约定](AGENTS.md)。
