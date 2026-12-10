# Qwen3-1.7B 项目记忆与交接

**最近交接：2026-12-10（中国标准时间）**　本工程是 `NeuralMemory` 双模型研究中的 **1.7B 轻量化复现与机理实验平台**，共用相邻 `..\Qwen3-4B\.venv` 离线 Python 环境；跨模型共同目标、决策与进度见 [ResearchHub](../ResearchHub/PROJECT_MEMORY.md)。

## 固定基座与上游快照（来源核验 + 机器实测）

- **冻结基座**：官方后训练 `Qwen/Qwen3-1.7B`（revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`，Apache-2.0，BF16，28 层、隐藏宽 2048、16 Q 头、8 KV 头、头维 128；11 项文件通过 `model/SHA256SUMS.txt` 校验，清单 SHA-256 `a9d4c12b...`）。部署与基础冒烟见 [README.md](README.md)。
- **上游参考**：`xiaol/Multi-state-RWKV-online-memory` 固定 commit `fdfbf2164068df0ff34f8c1b5a431cbc10105628` 的 `experiments/write_clear_read/` 只读快照存放在 [upstream/](upstream/UPSTREAM_SOURCE.json)（上游未公开其本地 1.7B 权重 revision，本机所有实验均以本机固定快照为准）。

## 实验进展与交接

### 2026-12-10 · `1.7B-01` 可学习单状态 `memkv`（`single_qread_ai`）复现与探针诊断

**机器实测、来源核验与研究解释。** 在冻结 `Qwen3-1.7B`（BF16）上独立复现上游最强单状态配置（挂钩 6 层 `[4, 8, 12, 15, 19, 23]`、`mem_dim=128`、55.46M 纯单层线性适配器、`attn_input` 写入 + 门控 Delta-Rule 矩阵状态 + 未旋转查询内容寻址读出，3,000 步 × batch 16，`seed=1`）。完成 50 步 GPU 冒烟与 3,000 步全量冷启动运行（`runs/memkv-qwen1p7b-k8-single-3000`），只读审计 [audit_memkv_repro.py](tools/audit_memkv_repro.py) 输出 **`AUDIT_OK`**：5 项预注册门槛全过、无槽位等价差 `0.0`、冻结基座训练前后逐字节 SHA-256 一致、热/冷一致 `32/32`、4 个独立生产者 PID 互异、盲冷读自检拦截 `private/truth.json`。[完整报告](experiments/2026-12-10_memkv_single_qread_ai_repro.md) · [主脚本](tools/memkv_repro.py)

- **主结果（冷启动 256 条/集）**：
  - `synthetic_k4`：`correct FP32 = 0.6953`、`BF16 = 0.7031`、`donor = 0.0625`、`zero = 0.0273`、`in_context = 1.0000`（`correct − donor = +0.6328 [+0.5703, +0.6953]`，较上游 `+1.56 pp`）。
  - `synthetic_k8`：`correct FP32 = 0.5547`、`BF16 = 0.5586`、`donor = 0.0547`、`zero = 0.0312`、`in_context = 1.0000`（`correct − donor = +0.5000 [+0.4375, +0.5625]`，较上游 `-3.12 pp`）。
  - `synthetic_k16`：`correct FP32 = 0.4688`、`BF16 = 0.4727`、`donor = 0.1016`、`zero = 0.0352`、`in_context = 1.0000`（`correct − donor = +0.3672 [+0.2969, +0.4375]`，较上游 `-2.34 pp`）。
- **资源与复杂度实测**：训练峰值分配 `6.76 GiB` / 保留 `8.49 GiB`（均速 `1.21 s/step`）。**BF16 存盘把单条状态减半至 `3.0 MiB`（相对 FP32 `6.0 MiB`）且零精度损失**。稳态 256 问冷读耗时在 `k4/k8/k16` 间恒定约 **`4.10–4.28 s`**（`16.6 ms`/问，实测印证 $O(1)$ 读取且比明文 `base_in_context` 的 `11.53–14.20 s` 快 `2.7–3.3×`）；写端则随长度线性增长（`k8: 6.68 s` → `k16: 11.89 s`）。
- **能力两极分化与第 15 层探针发现**：
  - 9 类语义离散属性在 `k4 / k8 / k16` 合计达 **`92.6% / 76.2% / 60.9%`**（`pet` 与 `drink` 在 `k4` 达 `100%`）；
  - 3 类数字/序数属性全面坍塌：`lucky number`（`0%`）、`door code`（`0%`）、`birth month`（`10% / 6% / 0%`）。
  - 第 15 层隐空间与写门探针实测揭示两种不同根因：① `birth month` 属**语义锥体分辨率坍缩**（冻结层 `raw_h` 同类平均余弦 `0.9693`，过纯线性 `w_v` 后聚成 `0.9937`，写门 `val beta = 0.46` 未下降）；② `door code` 属**高熵多 token 过载下梯度主动止损**（`val beta` 从 `pet` 的 `0.48` 骤降至 `0.188`，放弃写入以保护其余事实）。

## 下一次交接（用户决策）

1. **当前已确认下一主线**：利用 1.7B 轻量化平台进入**“跨多轮经历流的行为塑形、真反转改判与偶发噪声抗扰”**方向（用可学习的门控 Delta-Rule 神经状态替代 4B 第 56–57 轮的手写外部计数公式，且升级为自然语言多轮持续流式写入，而非纯数字计数外壳）。
2. **明确保留的后续支线**：验证“**`memkv` 连续联想状态 + 极短（约 80 字节）显式学习便签**”的互补三层记忆架构，并与“冻结模型零训练 80 字节摘要”及“纯 80 字节便签（不带 `memkv`）”同预算对照。
3. **不再回头优化**：不强求连续神经矩阵无损背诵高熵随机密码/生造编号；也不回头修补 4B 早期手工胶水或事务期限 LoRA 细节。
