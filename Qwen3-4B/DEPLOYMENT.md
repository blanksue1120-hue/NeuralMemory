# Qwen3-4B 本地运行

本项目在原生 Windows 上运行官方 `Qwen/Qwen3-4B` 后训练权重，固定版本为 `1cfa9a7208912126459214e8b04321603b3df60c`。运行使用 RTX 5060 Ti、BF16 和 Transformers 的 Qwen3 实现。[官方权重快照](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c)

## 从 PowerShell 启动

```powershell
Set-Location 'D:\LLM_Workspace\Qwen3-4B'
.\.venv\Scripts\python.exe -B .\tools\qwen3_local.py --prompt '请用一句话解释自注意力。'
```

可以替换引号内的问题。 默认最多生成 32,768 个新 token，遇到结束标记会提前停止。单次运行可用 `--max-new-tokens 512` 等参数调整。每次启动加载一次本机权重，输出答案后退出并释放显存。默认使用确定性解码，并关闭思考输出。需要完整检查时，把 `--prompt` 及其内容换成 `--check`。检查会执行 GPU BF16 矩阵乘法、冻结模型前向、第 18 层隐藏状态读取和短文本生成。退出后可重新启动，项目缓存保存在项目目录。

| D 盘相对路径 | 内容 |
| --- | --- |
| `.venv\` | 独立 Python 3.12 环境 |
| `models\Qwen3-4B\` | 原始 safetensors 分片、tokenizer、配置、许可证及 `SHA256SUMS.txt` |
| `.cache\` | 此项目的 pip、Hugging Face、PyTorch、CUDA 与临时缓存 |
| `tools\qwen3_local.py` | 读取已校验权重并本地运行 |
| `tools\download_qwen3.py` | 按固定版本下载、续传及校验文件 |
| `requirements-windows.lock.txt` | 虚拟环境中实际安装的所有 Python 包版本 |

项目文件位于 `D:\LLM_Workspace\Qwen3-4B`。运行脚本将缓存和临时目录指向 D 盘，且仅加载本地权重。部署复用了本机 NVIDIA Windows 驱动和 D 盘的 Python 3.12，CUDA 运行库随 PyTorch 包安装。[PyTorch Windows 安装](https://pytorch.org/get-started/locally/) · [Qwen3 模型接口](https://huggingface.co/docs/transformers/model_doc/qwen3)

## 已验证的本机表现

2026-11-30，RTX 5060 Ti 全量加载冻结的 BF16 权重，输出两道算术题的正确答案。第 18 层隐藏状态形状为 `[1, 27, 2560]`。27 个输入 token 的这一轮，PyTorch 峰值显存分配为 7.509 GiB，峰值保留为 7.557 GiB。[部署验证记录](experiments/2026-11-30_E01_windows_deploy_smoke.md)

## 2026-12-05 工作目录迁移

**机器实测。** 原项目的 18 项顶层内容从工作区根目录同盘移入 4B 子目录。迁移前后，逐项文件数和字节数一致，共 29,734 个文件、17,497,161,589 字节。Git HEAD 均为 `2caa31b7d6c71cf1a42737858eddffbd8762c700`，既有未提交和未追踪内容在两次 Git 状态中一致。原始清单采集于迁移后修订文档和运行新实验之前。原始迁移清单保存在本机的 `archive/migration-2026-12-05.json`。

迁移后从新目录启动 Python 3.12.5，修复 Windows 虚拟环境内 21 个内嵌旧绝对路径的命令启动器及命令提示符和 Git Bash 激活脚本。已从新目录执行 `pip.exe --version`、`hf.exe --help`、`torchrun.exe --help`、`python -m pip check` 和 4B 启动脚本的 `--help`，并验证 PowerShell、命令提示符和 Git Bash 激活后的 Python 路径。 Git 对象完整性检查通过，模型目录原有 SHA-256 清单列出的 12 个文件全部复核一致，包括三份权重分片。

## 重建独立环境或续传权重

正常使用只需运行上面的命令。需要重建时，从一个空的项目虚拟环境开始。以下步骤仅影响当前 PowerShell 与项目目录。创建前确认 `.venv` 路径可以使用，已有版本可以暂时保留并换用一个新目录。

```powershell
Set-Location 'D:\LLM_Workspace\Qwen3-4B'
New-Item -ItemType Directory -Force '.\.cache\tmp' | Out-Null
$env:TEMP = Join-Path (Get-Location).Path '.cache\tmp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path (Get-Location).Path '.cache\pip'
$env:PIP_CONFIG_FILE = 'NUL'
& 'D:\py\python.exe' -m venv .venv
.\.venv\Scripts\python.exe -B -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.11.0+cu128'
.\.venv\Scripts\python.exe -B -m pip install --index-url https://pypi.org/simple -r requirements-windows.lock.txt
.\.venv\Scripts\python.exe -B -m pip check
```

如需重取权重，运行 `.\.venv\Scripts\python.exe -B .\tools\download_qwen3.py`。脚本先从 Hugging Face 取得固定版本的文件元数据，再核对 Qwen 官方 ModelScope 发布中的对应权重，续传后逐文件校验。现有完整文件会被重新核验。遇到校验失败时保留报错中的文件名，核对或移开损坏文件后再重试。[Qwen3 官方仓库](https://github.com/QwenLM/Qwen3) · [Qwen 的 ModelScope 发布页](https://modelscope.cn/models/Qwen/Qwen3-4B)

结束 PowerShell 可以撤销该会话的环境变量。虚拟环境和模型目录独立存放。备份时优先保留启动脚本、版本记录、权重校验清单及实验结果。

