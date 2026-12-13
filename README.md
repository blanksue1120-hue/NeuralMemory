# Qwen3-1.7B 本地部署

**来源核验。** 本机使用官方 `Qwen/Qwen3-1.7B` 后训练版，固定 revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`，Apache-2.0，BF16 safetensors，共 28 层、隐藏宽度 2048、16 个查询头、8 个 KV 头、头维 128。[官方固定快照](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) · [模型卡](https://huggingface.co/Qwen/Qwen3-1.7B/blob/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/README.md) · [配置](model/config.json)

## 在 Windows 上使用

用相邻 4B 目录的现有 Python 环境，1.7B 权重与缓存独立留在本目录。默认在 RTX 5060 Ti 上用 BF16，`--device cpu` 使用 FP32。推理只读本地权重，贪婪解码。聊天模式关闭思考，补全模式直接续写原文并且只显示新增文本。

```powershell
Set-Location 'D:\LLM_Workspace\Qwen3-1.7B'
$python = '..\Qwen3-4B\.venv\Scripts\python.exe'
& $python -B .\run.py --prompt '请用一句话解释什么是注意力。' --max-new-tokens 64
& $python -B .\run.py --mode completion --prompt '中国的首都是' --max-new-tokens 24
& $python -B .\run.py --check --max-new-tokens 16
```

## 核验和重新下载

`model` 存放原始权重、分词器、配置、许可与 [SHA-256 清单](model/SHA256SUMS.txt)。下载器读取固定 Hugging Face revision 的文件元数据。小文件按 Git blob 校验，ModelScope 镜像提供的 LFS 文件先比对官方 SHA-256 与大小，下载后再次校验实际文件。中断时同一命令从 `.cache\download` 续传。校验命令可离线运行。

```powershell
Set-Location 'D:\LLM_Workspace\Qwen3-1.7B'
& 'D:\py\python.exe' -B .\download.py --verify
# 仅在缺少模型文件时重新下载
& 'D:\py\python.exe' -B .\download.py
```

## Multi-State RWKV 对照

**来源核验。** 上游固定 commit 为 `fdfbf2164068df0ff34f8c1b5a431cbc10105628`。启动脚本与样例结果都记录作者机器的 `/root/x/models/Qwen3-1.7B`，样例另记录模型类型为 `qwen3`。公开记录未给出该路径对应的 Hugging Face 模型 ID、revision 或权重哈希。[上游启动脚本](https://github.com/xiaol/Multi-state-RWKV-online-memory/blob/fdfbf2164068df0ff34f8c1b5a431cbc10105628/experiments/write_clear_read/run_qwen.sh) · [样例结果](https://github.com/xiaol/Multi-state-RWKV-online-memory/blob/fdfbf2164068df0ff34f8c1b5a431cbc10105628/experiments/write_clear_read/runs/qwen1p7b_k8_single_qread/result.json)

**设计选择。** 部署与上游目录同名的官方后训练权重作为可追溯的复现参照。`Qwen/Qwen3-1.7B-Base` 对应另一套预训练权重。本地补全与聊天模式使用的是同一套已部署权重。[官方 Base 快照](https://huggingface.co/Qwen/Qwen3-1.7B-Base/tree/ea980cb0a6c2ae4b936e82123acc929f1cec04c1)

上游训练入口的 `--model` 接受本地模型目录。在本机可传 `D:\LLM_Workspace\Qwen3-1.7B\model`。上游写端直接对文章分词，问答读端使用关闭思考的聊天模板，并加载自己的 `memkv` attention。此目录的启动器使用 Transformers 的 SDPA 来验证底座和两个文本入口。后续运行记忆实验时，需用上游训练入口及其记忆模块。[上游训练入口](https://github.com/xiaol/Multi-state-RWKV-online-memory/blob/fdfbf2164068df0ff34f8c1b5a431cbc10105628/experiments/write_clear_read/train.py)

## 2026-12-05 本机验证

**机器实测。** 11 个文件共 4,079,448,540 字节，下载校验与离线 SHA-256 复核通过。使用 Python 3.12.5、PyTorch 2.11.0+cu128、Transformers 4.57.6，冻结 1,720,574,976 个参数，固定种子 0 并用贪婪解码。CPU FP32 与 RTX 5060 Ti BF16 都生成算术答案 `12`，且对「中国的首都是」续写出以「北京」开头的文本。聊天和续写在第 18 层的隐藏状态分别为 `[1, 27, 2048]` 与 `[1, 3, 2048]`。两种输入的下一 token logits 均为 `[1, 1, 151936]`。CUDA 运行中 PyTorch 峰值分配为 3.785 GiB，峰值保留为 3.791 GiB。[CPU 原始结果](smoke-cpu.json) · [CUDA 原始结果](smoke-cuda.json)

首轮 Transformers 继承了官方采样默认项。启动器随后显式关闭配置继承并复跑，以上数据以复跑为准。[首轮 CPU 输出](.cache/smoke-cpu-sampling-default.json) · [首轮 CUDA 输出](.cache/smoke-cuda-sampling-default.json)

## 研究进展与实验入口

- **项目记忆与交接**：[PROJECT_MEMORY.md](PROJECT_MEMORY.md) · [跨模型共同记忆](../ResearchHub/PROJECT_MEMORY.md) · [双模型进展](../ResearchHub/RESEARCH_PROGRESS.md)
- **首轮神经记忆复现（2026-12-10，已通过只读审计 `AUDIT_OK`）**：[1.7B-01 · 单状态 `memkv`（`single_qread_ai`）独立复现与冷启动审计](experiments/2026-12-10_memkv_single_qread_ai_repro.md)（脚本：[memkv_repro.py](tools/memkv_repro.py) · [audit_memkv_repro.py](tools/audit_memkv_repro.py)）
- **流式自然语言神经记忆与行为塑形（2026-12-10，均通过只读审计 `AUDIT_OK`）**：
  - [1.7B-02 · 流式经历累积、真假反转与偶发异常抗扰](experiments/2026-12-10_memkv_stream_behavior.md)（脚本：[memkv_stream_behavior.py](tools/memkv_stream_behavior.py) · [audit_memkv_stream_behavior.py](tools/audit_memkv_stream_behavior.py)）
  - [1.7B-02b · 右填充反侧信道修复、12 模板多样性复验与开放域盲测](experiments/2026-12-10_memkv_stream_behavior_02b.md)（脚本：[memkv_stream_behavior_02b.py](tools/memkv_stream_behavior_02b.py) · [audit_memkv_stream_behavior_02b.py](tools/audit_memkv_stream_behavior_02b.py)）
- **训练极短显式便签与双轨互补对照（2026-12-10 至 2026-12-11，均通过只读审计 `AUDIT_OK`）**：
  - [1.7B-03 · 训练 80 字节滚动工作记忆便签 LoRA vs `memkv` 与双轨融合](experiments/2026-12-10_learned_80b_note_03.md)（脚本：[learned_80b_note_03.py](tools/learned_80b_note_03.py) · [audit_learned_80b_note_03.py](tools/audit_learned_80b_note_03.py)）
  - [1.7B-03b · 去模板化统一开放 80B 便签写手与零重叠自由口语盲测](experiments/2026-12-10_learned_80b_note_03b.md)（脚本：[learned_80b_note_03b.py](tools/learned_80b_note_03b.py) · [audit_learned_80b_note_03b.py](tools/audit_learned_80b_note_03b.py)）
  - [1.7B-04 · 规则内化超短指令、1-Token 早停、块级刷新与防残词整词浓缩（路线 B）](experiments/2026-12-11_learned_80b_note_04.md)（脚本：[learned_80b_note_04.py](tools/learned_80b_note_04.py) · [audit_learned_80b_note_04.py](tools/audit_learned_80b_note_04.py)）
- **读端双轨动态门控与拒答探针（2026-12-11，已通过只读审计 `AUDIT_OK`）**：
  - [1.7B-05 · 路线 A2 读端三大家族动态门控对照、跨写手 `03b` 零重训迁移与双轨缺失拒答探针](experiments/2026-12-11_dual_read_gate_05.md)（脚本：[dual_read_gate_05.py](tools/dual_read_gate_05.py) · [audit_dual_read_gate_05.py](tools/audit_dual_read_gate_05.py)）
  - [1.7B-06 · 切入点 3 对称双轨自信门控、切后安全阀与主动澄清追问写回冷读闭环](experiments/2026-12-11_active_clarify_loop_06.md)（脚本：[active_clarify_loop_06.py](tools/active_clarify_loop_06.py) · [audit_active_clarify_loop_06.py](tools/audit_active_clarify_loop_06.py)）
- **零重训困难压力迁移测试与 V5 写手因果除虫（2026-12-11 至 2026-12-12，均通过只读审计 `AUDIT_OK`）**：
  - [1.7B-07 · 全冻结零重训五维困难压力迁移测试（`S1–S5`）与失效机理逐维解剖](experiments/2026-12-11_stress_transfer_07.md)（脚本：[stress_transfer_07.py](tools/stress_transfer_07.py) · [audit_stress_transfer_07.py](tools/audit_stress_transfer_07.py)）
  - [1.7B-08 · V5 纯 80 字节极速写手、三方因果除虫消融与多场景 80B 物理墙证明](experiments/2026-12-12_learned_80b_note_08.md)（脚本：[learned_80b_note_08.py](tools/learned_80b_note_08.py) · [audit_learned_80b_note_08.py](tools/audit_learned_80b_note_08.py)）
- **路线 A1 场景/时期显式路由多槽架构、路由器加固与多槽交互追问闭环（2026-12-12 至 2026-12-13，均通过只读审计 `AUDIT_OK`）**：
  - [1.7B-09 · “三个张伟”显式路由多槽记忆架构（多槽便签 vs 多槽 `memkv` vs 槽内双轨）与 V5.1 历史新高](experiments/2026-12-12_multislot_route_a1_09.md)（脚本：[multislot_route_a1_09.py](tools/multislot_route_a1_09.py) · [audit_multislot_route_a1_09.py](tools/audit_multislot_route_a1_09.py)）
  - [1.7B-09b · `SlotRouter v2` 单变量加固与全 16 考场无 Oracle 端到端反超开卷](experiments/2026-12-12_router_hardening_09b.md)（脚本：[router_hardening_09b.py](tools/router_hardening_09b.py) · [audit_router_hardening_09b.py](tools/audit_router_hardening_09b.py)）
  - [1.7B-10 · 最小充分追问器 `ClarifyLoRA` 与多槽三路盲冷读交互闭环](experiments/2026-12-13_clarify_loop_10.md)（脚本：[clarify_loop_10.py](tools/clarify_loop_10.py) · [audit_clarify_loop_10.py](tools/audit_clarify_loop_10.py)）
