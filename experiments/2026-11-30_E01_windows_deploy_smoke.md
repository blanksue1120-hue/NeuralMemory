# E01 · Qwen3-4B 本地部署验证

## 问题与运行身份

2026-11-30（Asia/Shanghai）。验证 RTX 5060 Ti 能在原生 Windows 独立环境中运行固定 Qwen3-4B，检查模型全量驻留显卡、冻结参数及读取内部隐藏状态。两条固定算术输入用于检查启动路径和可见输出。

## 复现所需材料

- **机器实测**　Windows、RTX 5060 Ti，驱动 621.01，计算能力 12.0，系统识别 31.616 GiB 主存。用户报告已升级至 32 GB。
- **环境**　Python 3.12.5，PyTorch 2.11.0+cu128，框架 CUDA 12.8，Transformers 4.57.6，Accelerate 1.12.0。完整版本见 [依赖记录](../requirements-windows.lock.txt)。
- **来源核验**　Qwen3-4B，revision `1cfa9a7208912126459214e8b04321603b3df60c`，Apache-2.0。核对全部 12 个文件，总计 8,060,925,056 字节。Hugging Face 权重直连中断后，从 Qwen 官方 ModelScope 发布续传对应的 LFS 文件，并按固定 revision 的元数据核对每个文件。[校验清单](../models/Qwen3-4B/SHA256SUMS.txt) · [官方快照](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c)
- **输入与设置**　使用单条中文问题、模型自身聊天模板、关闭思考模式、确定性解码、BF16 权重、SDPA。测试不涉及抽样种子。固定输入已包含在命令或本地启动脚本中。

## 方法与原始输出

在 PowerShell 中，从项目根目录运行下面的命令。

```powershell
.\.venv\Scripts\python.exe -B .\tools\qwen3_local.py --check
.\.venv\Scripts\python.exe -B .\tools\qwen3_local.py --prompt '请直接回答：9加6等于多少？' --max-new-tokens 24
```

[第一次启动原始 JSON](2026-11-30_qwen3-4b_windows_smoke.json)。第二次以常规参数独立启动，退出码为 0，输出 `9加6等于15。`

| 检查 | 结果 |
| --- | --- |
| 原生 BF16 矩阵乘法 | 全 1 的 16×16 矩阵相乘，输出元素为 16.0 |
| 基座 | 4,022,468,096 个参数，全部冻结并驻留在 GPU |
| 第 18 层 | 形状 `[1, 27, 2560]`，BF16，值均有限 |
| 短生成 | 27 个输入 token，生成 3 个 token，文本为 `12` |
| 单次计时 | 模型和 tokenizer 加载 2.857 秒；生成 0.400 秒 |
| 内存峰值 | PyTorch 峰值显存分配 7.509 GiB，保留 7.557 GiB。进程工作集峰值 4.646 GiB |

## 核验、解释与交接

短输入的 GPU 前向、可见文本生成和隐藏状态读出均通过。这些内存与时延数据对应单次短输入，长上下文、批量与记忆模块需要分别测量。后续 E01 的有历史和无历史任务对照可沿用同一权重和环境。
