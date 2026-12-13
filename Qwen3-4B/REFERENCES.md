# 文献、开源项目与候选权重跟踪表

**最近核对：2026-11-29。** 先读 MemoryLLM 的方法图，再读 TTT 如何把小模型参数当作状态，随后用 Titans/MIRAS 比较写入与遗忘。若只读一个工程案例，先看 Multi-State RWKV 的写入、清空、再读取对照。每次深读后在文末追加“版本、理解到哪、可迁移机制、证据边界、下一动作”。当前均为上游来源核对，本项目尚未复现实验。

## 内部神经记忆与运行时学习

| 项目 / 来源 | 谁发布了什么 | 读什么、拿什么做实验 | 成熟度与证据边界 |
| --- | --- | --- | --- |
| MemoryLLM / M+ · [ICML 论文](https://proceedings.mlr.press/v235/wang24s.html) · [M+ 论文](https://arxiv.org/abs/2502.00592) · [作者代码](https://github.com/wangyu-ustc/MemoryLLM) | 作者提供原方法、扩展方法与实现 | 画出固定容量潜空间记忆池怎样接收新片段、怎样被后续查询访问；分清 M+ 的长期存储与原始池。对照 E03 的容量限制与覆盖。 | 论文及研究代码可查。作者训练的记忆接口与基座有配合关系；迁移到冻结 Qwen 仍需训练/验证接口。 |
| TTT · [论文](https://arxiv.org/abs/2407.04620) · [官方 PyTorch](https://github.com/test-time-training/ttt-lm-pytorch) | 作者的 TTT-Linear、TTT-MLP 和参考实现 | 把小线性模型或 MLP 的参数当隐藏状态，用测试序列提供的自监督信号更新。手推一次梯度更新，区分慢参数训练与测试期快更新。 | 研究架构；想跨请求继承状态，仍要设计边界、序列化、重置和污染测试。 |
| Titans · [论文](https://arxiv.org/abs/2501.00663) · [团队解释](https://research.google/blog/titans-miras-helping-ai-have-long-term-memory/) · [社区复现](https://github.com/aryateja2106/neural-memory-reproduction) | 原作者发表方法；链接中的实现由社区维护 | 追踪关联误差、梯度式“惊讶度”、动量和衰减怎样影响写入。先独立对照一项更新规则。 | 论文方法与复现分列。论文对长上下文任务的结果限定在其架构、训练与数据条件。 |
| MIRAS · [论文](https://arxiv.org/abs/2504.13173) · [团队解释](https://research.google/blog/titans-miras-helping-ai-have-long-term-memory/) · [社区复现](https://github.com/aryateja2106/neural-memory-reproduction) | 作者的序列建模/在线优化框架；社区将公式实现为代码 | 列一张自己的“记忆表示、关联目标、保留约束、更新算法”表，给 E04 挑两个只差保持项的方案。 | 适合比较设计；采用某个具体实例才有可测性能，不能给整个框架一个本机分数。 |
| Nested Learning / HOPE · [论文](https://arxiv.org/abs/2512.24695) · [社区实现](https://github.com/Ray0907/Hope) | 作者提出多层、不同频率的学习过程及 HOPE 架构；所列 PyTorch 代码为社区实现 | 画出一个快状态、一个慢状态何时读写，再做有/无慢巩固实验；记录更新频率与总计算量。 | 前沿研究；社区对未公开实现细节的取舍，须逐条对照公式。 |

## 循环状态架构与混合原型

| 项目 / 来源 | 谁发布了什么 | 与主线的连接 | 成熟度与证据边界 |
| --- | --- | --- | --- |
| Transformer-XL · [论文](https://arxiv.org/abs/1901.02860) · [作者实现](https://github.com/kimiyoung/transformer-xl) | 作者的跨段递归、相对位置与参考代码 | 前段隐藏表示可供下一段注意力访问。手画两段并标出梯度截断、缓存长度和位置。 | 经典研究基线；长程可见性、跨重启继承及按经历更新快参数是三个可分别检验的性质。 |
| Mamba · [论文](https://arxiv.org/abs/2312.00752) · [作者实现](https://github.com/state-spaces/mamba) | 作者提出选择性状态空间模型并维护实现 | 研究输入依赖的状态转移与有限容量，和固定窗口/矩阵记忆做成本比较。 | 有实现与算子，整套架构的性能需按安装条件复现。初期做机制对照即可。 |
| Multi-State RWKV Online Memory · [社区项目与实验](https://github.com/xiaol/Multi-state-RWKV-online-memory) | 维护者自己的研究原型，含冻结基座、独立状态、读写接口及对照 | 优先读仓库 experiments/write_clear_read。画出传入问题的原文与状态两条通路，追踪供体互换、清零、读出是否绕过递归状态。 | 仓库区分了合成联想任务、模型选择题与其他任务，也报告过读端泄漏、旁路和缺少清零对照。旧对话摘录的分数属于特定设置，不能代替新版本复测。 |

## 外部情景记忆与 Agent 运行环境

| 项目 / 来源 | 谁发布了什么 | 可借鉴的对照 | 成熟度与证据边界 |
| --- | --- | --- | --- |
| MemRL · [论文](https://arxiv.org/abs/2601.03192) · [作者实现](https://github.com/MemTensor/MemRL) | 在情景记忆上通过运行时反馈学习经验价值 | 分别测“只按相似度检索”和“同时用经历价值”；分开记忆库值更新与神经快权重更新。 | 有论文和研究代码；按具体任务、奖励来源和检索预算评价。 |
| Letta / MemGPT · [原论文](https://arxiv.org/abs/2310.08560) · [官方入口](https://github.com/letta-ai/letta) · [当前代码](https://github.com/letta-ai/letta-code) | MemGPT 提出分层管理上下文；Letta 提供有状态智能体运行环境，官方入口指向 letta-code | 看身份、核心记忆与归档如何跨会话恢复。可做 E05 生命周期参照。 | 工程产品/运行环境，版本和入口会变化。状态可持久化本身不能证明发生了参数学习。 |
| Graphiti · [官方仓库](https://github.com/getzep/graphiti) | 项目方维护的时序知识图谱工具 | 区分事实何时成立与系统何时获知；用“昨天发生，今天才收到”的更正检验查询和来源追溯。 | 可用工程库，需要后端与抽取流程。按提取错误、过期事实、检索开销拆分成绩。 |
| Mem0 · [官方仓库](https://github.com/mem0ai/mem0) | 项目方维护的记忆提取、更新与检索层 | 固定可见 token 和 top-k，与显式摘要、独立状态比较；计入抽取调用和存储开销。 | 工程组件。有服务和开源代码，使用本地或托管组件时记录具体配置。 |

## Transformer 基础与从零训练

| 材料 | 使用方式与验收 |
| --- | --- |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [KV 缓存说明](https://huggingface.co/docs/transformers/en/cache_explanation) | 从原始 encoder–decoder 中只拆解 decoder 的因果自注意力；在纸上标出第三个 token 能看到哪些位置，解释为何复用前缀 K/V 可以节省计算。 |
| [nanochat 作者仓库](https://github.com/karpathy/nanochat) | 教学工程，读 tokenizer → 预训练 → 验证 → 采样 → 可选 SFT 的入口。另起单卡小配置，记录参数数目、训练 token 数和吞吐。作者的整体成本与时间不能直接迁移到这台机器。 |
| [Qwen3 技术报告](https://arxiv.org/abs/2505.09388) | 与具体模型卡交叉核对训练阶段及模型家族。实验固定到下表中的具体权重。 |

## 已核验的候选权重

以下 revision 是本轮从发布者文件页核到的可复现候选。许可按该发布者的模型卡记录；实施时连同 LICENSE、tokenizer、配置、文件名和下载校验一起归档。**上游文件存在；本机尚未加载。**

| 用途 | 精确发布与固定版本 | 架构、格式和许可 | 本机试验的选择 |
| --- | --- | --- | --- |
| 主线首选 | [Qwen/Qwen3-4B 固定快照](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c)，revision `1cfa9a7208912126459214e8b04321603b3df60c` | 初版预训练加后训练的稠密 decoder-only，Qwen3ForCausalLM，约 4.0B，36 层，32 个 Q 头/8 个 KV 头，隐藏宽 2560，头维 128。safetensors 分片，仓库约 8.06 GB，Apache-2.0。[模型卡](https://huggingface.co/Qwen/Qwen3-4B) · [配置](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/config.json) | 首测单条短文本、指定层读出；记录聊天模板及思考模式。相似 ID 的 [4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base) 是另一预训练权重，不能混用成绩。 |
| 同系列对照 | [Qwen/Qwen3-8B 固定快照](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)，revision `b968826d9c46dd6066d109eabc6255188de91218` | 初版后训练稠密解码器，约 8.2B，36 层、32 Q / 8 KV，仓库约 16.4 GB，Apache-2.0。[模型卡](https://huggingface.co/Qwen/Qwen3-8B) | 首选评估有足够余量的量化路径。另记量化发布者或转换器、格式、来源哈希和后端；同一量化基线再开关记忆。 |
| 跨架构行为对照 | [Google 官方 QAT Q4_0 GGUF 固定快照](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf/tree/29d097773436b69ff9feafd636ab4cf873786537)，revision `29d097773436b69ff9feafd636ab4cf873786537` | Gemma 4 12B 是统一多模态架构；此候选为指令版的 QAT 导出，Apache-2.0。文本主文件 `gemma-4-12b-it-qat-q4_0.gguf` 列为 6.98 GB，仓库另列 175 MB 的 mmproj 文件。[官方模型卡](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf) · [架构说明](https://developers.googleblog.com/gemma-4-12b-the-developer-guide/) | 先在文本任务核验推理、模板、速度和峰值。GGUF 推理后端的层读出和可训练接口须单独验证；若只支持生成，归入行为比较。 |

“Q4”指一类量化规格。Google 官方 QAT Q4_0 与第三方 Q4_K_M 的转换、张量格式和文件会不同。磁盘文件大小只用于下载预算，不能据此推定显存峰值。8B 与 12B 的跨模型结果受 tokenizer、聊天模板、解码策略及量化差异影响，应同时报告各自不带记忆的成绩。

## 后续维护

| 日期 | 对象 / 具体版本 | 阅读或复现进度 | 下一动作 |
| --- | --- | --- | --- |
| 2026-11-29 | 上述论文、实现与模型发布页 | 完成索引、类别与来源身份核验。本机复现数为 0。 | 精读 MemoryLLM 的写/读通路；用 E00 的四种条件重画其信息流，列出哪些对照可直接迁移。 |

新增条目时留下作者或组织、官方入口、论文版本/代码 commit、许可与检查日期、复现状态及对应实验号。仓库自报的能力或分数注明任务、样本量、基线和版本；无法追溯时只保留为线索。

## 自主澄清与提问时机 · 2026-12-03

| 论文及来源身份 | 与本项目的对应关系 | 核验与边界 |
| --- | --- | --- |
| Zhang、Knox、Choi，*Modeling Future Conversation Turns to Teach LLMs to Ask Clarifying Questions*，ICLR 2025。[作者论文 v2](https://arxiv.org/abs/2410.13788v2) | 用模拟的后续对话结果构造训练偏好，可参考其同时评价问与不问的做法。 | 来源核验为作者摘要与版本信息，未复现。下一步把开放域问答的效用换成本项目的正确更正、错误覆盖和澄清成本。 |
| Zhang、Choi，*Clarify When Necessary: Resolving Ambiguity Through Interaction with LMs*，Findings of NAACL 2025。[ACL 论文页](https://aclanthology.org/2025.findings-naacl.306/) | 可参考何时澄清的独立评估，以及自然请求存在多种解释时如何计算提问价值。 | 来源核验为出版方摘要，未复现。项目需要额外检验对方也不知道时能否保持待核。 |
