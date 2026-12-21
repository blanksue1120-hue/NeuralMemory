# 持续性人工认知系统

**基于冻结 Transformer 的神经记忆、持续状态与在线学习**

如果两个智能体读到同一个问题，却因先前经历不同而做出不同选择，我们怎样判断差异来自继承的记忆？本项目用可以暂停、恢复、清空和分叉的实验来回答。第一项研究只要求做到一件事：**在新进程里拿走原始事件文本，检查先前的经历是否仍能改变下一次判断。**

**当前研究入口**　[第 65b 轮：Stage 2 路线 II 外科修复版——早中层 `(2,5,8,12)` + 因果 EMA 零中心秩一 Delta 算子与冻结底座双导线盲测（`AUDIT_OK`, `37m26s`, `0` CU, `40 ms/轮` 恒定 $O(1)$ `260 KiB` 状态，`M1/d8 93.8% / R²=+0.407` 双种子复现且 `T1_sealed_63d` 全线显著胜 `4B-63` 五基线，总体 `2/7` 门槛 `NO-GO` 上云，精准锁定 `d=32` 单中心串组、正交漂移方差与双导线 2 项瓶颈）](experiments/2026-12-21_stage2_route2_65b.md) · [第 65 轮：Stage 2 路线 II 本机 5060 Ti 连续增量神经经验算子小规模可行性检验（`AUDIT_OK`，0 CU，`57 ms/轮` 恒定 $O(1)$ `256 KiB` 状态，三臂均卡 `0.23105=ln2/3` 鞍点 `0/5` 过关，精确定位 DC 坍缩、Delta 谱爆炸、题面盲化与 1-bit 信用绝壁 4 大根因）](experiments/2026-12-21_stage2_route2_65.md) · [第 64 轮：Stage 2 路线 I 零训练 Level-0 双区默认槽、全局槽上限、提交前防污染、自动跨槽与写速消融（`10/12` 门槛过关，`S5 4K/8K 0%→75%`、`S2` 污染清零、跨槽盲路由 `90.6%`、写速 `289 ms/轮`）](experiments/2026-12-21_stage2_route1_64.md) · [第 63 轮：Stage 2 零训练决定性分叉诊断（`63A/B/C/D`：`memkv` 35 ms 写速 vs 便签 1.21 s、零训练跨槽 `90.6%`、`63D` 经验校准原文开思考全崩）](experiments/2026-12-19_stage2_fork_diag_63.md) · [第 62 轮：Route C 终局公平大考（4B 全栈关思考 vs 4B 原文开思考，四大战区全压测）](experiments/2026-12-19_endgame_thinking_boss_62.md) · [第 61b 轮：Route C 原生 `ClarifyLoRA-4B`、双边熵守卫与 242 案三路盲闭环（16 库 `95.28%` / E2E `85.1%`）](experiments/2026-12-18_native_clarify_loop_61b.md) · [第 61a 轮：Route C 原生 4B 6 层多槽 `memkv-4B` 与双信号 `SafeSym-4B`（16 库 `94.80%` 统计追平原文）](experiments/2026-12-18_native_memkv_dual_61a.md) · [第 60b 轮：Route C 中文解耦 `NoteLoRA-4B-CN` 与 `SlotRouter-4B-v2`](experiments/2026-12-15_native_cn_polish_60b.md) · [第 60 轮：Route C 原生 `SlotRouter-4B` 与中英双语 `NoteLoRA-4B`](experiments/2026-12-15_native_explicit_60.md) · [第 59 轮：Route C 零训练 4B 跨尺度诊断与 16 GiB 显存微基准](experiments/2026-12-15_cross_scale_diag_59.md) · [第 58 轮：第 6 层残差 vs 额外 K/V 硬基线](experiments/2026-12-08_kv_vs_layer6_baseline.md) · [第 57 轮：真假反转与误报](experiments/2026-12-05_policy_change_timing.md) · [第 56 轮：改判与历史保留](experiments/2026-12-05_policy_continuity.md) · [项目交接](PROJECT_MEMORY.md) · [双模型研究进展](RESEARCH_PROGRESS.md)

**前期事务与读写研究**　[千问自主决定何时追问及答后修改记忆](experiments/2026-12-03_autonomous_question.md)、[在近似项目上的迁移](experiments/2026-12-03_clarification_transfer.md)、[互换答复的因果对照](experiments/2026-12-03_clarification_turn_ablation.md)和[权限续训的代价](experiments/2026-12-03_clarification_authority_refit.md)是最新实测。上一阶段的[没有记录编号时怎样回忆](experiments/2026-12-03_unindexed_recall.md)、[谁可以改动哪份记忆](experiments/2026-12-03_scoped_revision.md)、[认错项目后是否写坏记忆](experiments/2026-12-03_near_project_revision.md)及[相同字节预算](experiments/2026-12-03_recall_byte_budget.md)记录了无编号读写的边界。此前的[待核记录如何更新](experiments/2026-12-03_pending_forks.md)、[旧发问通路的跨场景检验](experiments/2026-12-03_question_domain_transfer.md)和[用同一份神经状态回答不同问题](experiments/2026-12-03_record_layer_transfer.md)展示了单条经历的能力。上一阶段的[让千问根据信号自己发问](experiments/2026-12-03_question_signal_refit.md)和[对方答不上来时怎样登记待核](experiments/2026-12-03_question_evidence_aid.md)记录了首次受控结果。[换说话人的失败样例](experiments/2026-12-03_question_signal_transfer.md)与[只去掉署名的配对重放](experiments/2026-12-03_question_selection_replay.md)解释了为什么少数措辞会改变选择。上次的[预设问句实验](experiments/2026-12-03_learned_one_question.md)保留作参照。上一阶段的[来源可信度验收](experiments/2026-12-02_source_composition.md)与[等预算主动核实](experiments/2026-12-02_source_audit_budget.md)可按需回查。　[自主研究实验日志](experiments/RESEARCH_LOG.md)按完成顺序记录实验目的、结果、失败原因和阶段决定。查阅阶段验收与接续方向，见[路线图](ROADMAP.md)及[项目交接](PROJECT_MEMORY.md)。

## 2026-12-02 实验记录

[写入干扰诊断与保护项试验](experiments/2026-12-02_write_interference.md)。保护旧读数使新测试集的目标符号正确率比普通微调提高 4.17 个百分点，两种自由回答也有改善。

[训练问法多样性与持续记忆迁移](experiments/2026-12-02_prompt_diversity.md)。固定预算的四问法轮换未确认未见问法收益，原问法表现下降。

[同层与交叉接线配对实验](experiments/2026-12-02_layer_correspondence.md)。192 个新分支、两次训练；主测试没有确认同层读数回注本层有稳定优势。

[增强记忆注入与逐层关闭试验](experiments/2026-12-02_memory_steering.md)。在独立主测试的 48 对新经历中，14 对产生了分别正确的相反路线建议。

[第 18 层注入与自由生成](experiments/2026-12-02_layer18_injection.md)。恢复记忆提高了短提示下的原始 A/B 选择正确率，自由生成的一句话仍统一推荐 A。

## 2026-12-01 实验入口

两轮记忆实验已在本机运行，包含冻结 Qwen、明文历史、独立记忆、清零、交换与重启恢复。[运行命令、结果和失败样例](experiments/2026-12-01_two_round_memory.md)。

## 从这里继续

| 想做什么 | 打开 |
| --- | --- |
| 从一个实际案例读懂整个项目、各层传什么、接下来如何验收 | [项目通俗导读与信号链路](PROJECT_GUIDE.md) |
| 恢复上一次讨论，知道哪些已经决定、哪些还要实验 | [研究背景、决策与下次交接](PROJECT_MEMORY.md) |
| 开始下一课，查看每个阶段怎样算完成 | [学习与研究路线](ROADMAP.md) |
| 启动本机 Qwen3-4B，查看依赖和重建方法 | [本地部署与运行](DEPLOYMENT.md) |
| 了解这台电脑的实测条件，学习 Windows / WSL 操作 | [硬件、环境与 Linux 入门](ENVIRONMENT.md) |
| 找论文、作者实现、社区复现和精确的模型版本 | [文献、工程与模型跟踪表](REFERENCES.md) |
| 开始一次运行，留下能复现的记录 | [实验记录模板](experiments/TEMPLATE.md) |
| 回查历史论证及当时的措辞 | [《介绍LLM基本架构》原始对话记录（JSON）](archive/conversation.json) |

## 部署记录 · 2026-11-30

沿用本机 Codex「LLM」项目，目录 `D:\LLM_Workspace`。**Qwen3-4B 已在 Windows 本地部署并通过 GPU 推理和隐藏状态检查。** 环境、权重和项目缓存放在 D 盘。启动见[本地运行说明](DEPLOYMENT.md)，实测见[部署验证记录](experiments/2026-11-30_E01_windows_deploy_smoke.md)。

**主线**从冻结的 Qwen3-4B 和一个独立的小记忆模块起步。对齐当前输入，对照完整可见历史、无历史、外部检索，以及继承或清空的神经状态。**教学辅线**从零训练约 10M–30M 参数的 decoder-only Transformer，单独记录 tokenizer、训练和验证过程。两条线可以交替学习。

**部署时的下一步计划**：在现有 Windows Python 中完成路线图的 E00。用两个虚构事件流测试状态能否独立恢复、分叉和计分。它只需标准库。E01 的 GPU 与模型启动检查已通过，可开展完整历史和无历史的任务对照。[E00 规格与验收](ROADMAP.md)

## 怎样维护

每次开始读本页及项目记忆末尾的交接。结束时追加“做了什么、证据在哪里、下次从哪一步开始”。实测结果进入独立实验记录，文献更新注明来源与日期。路线调整保留旧决策和变更理由。原始对话用于溯源，里面的规格、旧建议和示意代码按历史材料理解。

## 2026-12-05 · 双模型工作区与当前研究入口

迁移后运行 4B 命令先进入 `D:\LLM_Workspace\Qwen3-4B`。外层目录为[双模型总览](../README.md)。本阶段已从单次事务转入跨经历策略更新：见[第 56 轮：改判与历史保留](experiments/2026-12-05_policy_continuity.md)、[最新项目交接](PROJECT_MEMORY.md)和[额外 K/V 对照计划](ROADMAP.md)。
