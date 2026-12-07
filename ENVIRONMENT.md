# 硬件、开发环境与 Linux 入门

**2026-11-30 部署后复测（Asia/Shanghai）**。用户报告升级至 32 GB，Windows 实测可识别约 31.6 GiB 主存。D 盘独立环境已安装 Python 3.12 对应的 PyTorch 2.11.0+cu128、Transformers 4.57.6 和 Accelerate 1.12.0。RTX 5060 Ti 已通过 BF16 张量运算、Qwen3-4B 短输入推理和隐藏状态检查。[启动与恢复方法](DEPLOYMENT.md) · [原始实测](experiments/2026-11-30_qwen3-4b_windows_smoke.json)

2026-12-05 迁移后，4B 的模型、虚拟环境和项目缓存均在 `D:\LLM_Workspace\Qwen3-4B`。部署后实测 C 盘约余 20 GiB，D 盘约余 247 GiB。以下硬件表保留 2026-11-29 初审时的数值。WSL 作为需要 Linux 工具链时的后续教学路线。

## 机器究竟有什么

| 项 | 现场证据 | 对研究的影响 |
| --- | --- | --- |
| 系统与 CPU | Windows 10 专业版，64 位，10.0.19045。AMD Ryzen 5 9600X，6 核 12 线程。固件虚拟化与二级地址转换均返回 True | 解决了原记“RX9600X”的型号疑问。固件已报告虚拟化支持，可先从 Windows 功能层检查 WSL2。 |
| 主存 | CIM 返回 1 条、17,179,869,184 字节 = 16 GiB，类型 34（DDR5）。Speed 字段 4800，ConfiguredClockSpeed 为 6000。查询时 OS 空闲物理内存约 5.7 GiB | 区分标称字段、配置速率和可用内存。若要投入硬件预算，优先考虑 16×2 共 32 GiB；看加载峰值和换页再决定。 |
| 显卡、驱动 | NVIDIA GeForce RTX 5060 Ti，WDDM，驱动 621.01；驱动报告总量 16,311 MiB，一次查询空闲 15,039 MiB | 符合用户所述 16 GB 型号。桌面与其他进程也占用显存；新实验开始前重新采样。 |
| CUDA | nvidia-smi 显示 CUDA UMD 13.5。PATH 未发现 nvcc，常见 Windows Toolkit 安装目录未发现 | UMD 是驱动侧信息；本机 Toolkit 编译器版本和框架所带 CUDA 要分别检查。能识别显卡只是第一步。 |
| Windows Python | 当前 python 为 Miniconda base 3.13.13，Conda 26.3.2；py -3.12 指向 D:\py\python.exe，3.12.5。Conda 在本次列表仅显示 base。二者包元数据里均无 torch、transformers、accelerate、tokenizers、safetensors、bitsandbytes 或 huggingface-hub | E00 用 py -3.12 即可。需要 GPU 时另建环境，并按框架当时支持的 Python 版本选择。PyTorch CUDA 张量和模型未验证。 |
| 辅助工具 | Git 2.54.0.windows.1。docker、uv 在当前 PATH 未找到。当前检查未见 HF_HOME、HF_HUB_CACHE 或默认用户 hub 缓存 | 已登记工作区目前无 Git 仓库。全机可能另有未登记的环境或模型。 |
| WSL | wsl.exe 存在，--status 返回码 50，--list --verbose 返回帮助而未列出可用发行版。Win32_OptionalFeature 对 WSL 与 VirtualMachinePlatform 都返回 2（禁用）。本机帮助没有 --location 参数 | WSL2 尚未就绪。先决定发行版虚拟磁盘的目的地，再确认功能启用和重启。 [微软状态码](https://learn.microsoft.com/en-us/windows/win32/cimwin32prov/win32-optionalfeature) |

| 盘符 | 物理位置与本次可用空间 | 用途建议 |
| --- | --- | --- |
| C: | Disk 1，Predator SSD GM7000 1TB，NTFS，约 13.9 GiB | 系统盘。避免把框架、默认模型缓存和发行版虚拟磁盘都落到这里。 |
| D: | 同一块 Disk 1，NTFS，约 157.2 GiB | 现有项目 D:\LLM_Workspace；拟放研究工作集和模型缓存。C、D 之间复制抵御不了同一物理盘失效。 |
| E: | Disk 0，WDC WD10EZEX-21WN4A0，NTFS，约 330.9 GiB | 单独的物理盘，适合经确认后的冷备份；其容量不计入 D 盘可用 SSD 空间。 |

空间口径为 GiB（2³⁰ 字节），模型发布页一般用十进制 GB。原对话中的“SSD 约剩 300GB”为当时估计；今天为 D 盘安排一次下载时，以 D 盘当时的读数为准。D 的热数据与 E 的冷备份均须为具体实验记录实际路径。

## 为什么先 Windows，再 WSL2

Windows 足以学 tokenizer、写状态实验、读论文和做原生 PyTorch 试验。WSL2 则能沿用多数论文的 Linux shell、依赖说明和构建步骤，适合逐步学习命令、文件权限、远程终端与可复现的运行环境。开发位置与桌面选择可以独立：WSL2 能让你在 Windows 工作时学 Linux；远程控制客户端、办公文档往返后的字体/批注、具体游戏和外设，等需要评估 Linux 桌面时再逐项实测。独立 SSD 原生 Linux 可在第二阶段试用，双启动涉及引导、备份及分区选择，另行决定。[微软 WSL 安装条件](https://learn.microsoft.com/en-us/windows/wsl/install) · [跨文件系统工作指南](https://learn.microsoft.com/en-us/windows/wsl/filesystems)

## 课程一 · 读懂现有 Windows

在 PowerShell 逐行运行。以下均为查询，结束后无需回滚；硬件管理查询若被限制，可另用获准的只读查询。

| 命令 | 做什么 | 本机预期 |
| --- | --- | --- |
| `Get-Location` | 显示终端所在目录 | 在本项目打开时应是 `D:\LLM_Workspace\Qwen3-4B` |
| `Get-PSDrive C,D,E` | 看各卷使用量与余量 | 出现三个卷；空间可能随时间改变 |
| `Get-CimInstance Win32_Processor` | 查看 CPU 名称 | Ryzen 5 9600X |
| `Get-CimInstance Win32_PhysicalMemory` | 查看每条内存容量与配置速率 | 当前一条 16 GiB |
| `nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv` | 查驱动能看到的卡与可用显存 | 单行 RTX 5060 Ti；数值以查询时为准 |
| `Get-Command nvcc -ErrorAction SilentlyContinue` | 检查 CUDA 编译器是否在 PATH | 本次没有结果。要编译自定义算子时再处理 |
| `py -0p` | 列 Windows Python 启动器识别的解释器 | 本机列出 D:\py\python.exe |
| `py -3.12 -B -c "import sys; print(sys.version, sys.executable)"` | 打印 E00 使用的实际版本和路径 | 3.12.5，D 盘解释器 |
| `conda env list` | 列 Conda 已登记环境 | 本次显示 base |
| `wsl --status`、`wsl --list --verbose` | 分别查看 WSL 状态和发行版/版本 | 当前未就绪；配置成功后目标发行版一行末尾应为 2 |

## 课程二 · 第一次进入 Linux（后续有意启用时）

1. **先选存放位置。** 发行版的 Linux 文件系统通常在一个会增长的虚拟磁盘里。优先规划 D 盘的独立目录（例如 D:\WSL\UbuntuResearch），同时保留安装时所需的 C 盘临时空间。在当前旧版帮助没有 --location 的情况下，先核对微软当时提供的 WSL 更新与无发行版安装选项。将启用 Windows 功能、可能重启和发行版安装拆开确认。更新后用 `wsl --help` 查看是否支持指定安装位置；若仍无此选项，采用微软的导入到指定目录流程。**不要把默认安装直接当成本机的第一步。** [安装与导入命令](https://learn.microsoft.com/en-us/windows/wsl/basic-commands)
2. **认识两套文件系统。** `D:\LLM_Workspace\Qwen3-4B` 在 WSL 通常是 `/mnt/d/LLM_Workspace/Qwen3-4B`，适合初期访问文档。Linux 的家目录 `~` 位于发行版文件系统。大量小文件的训练代码、依赖和数据处理临时文件宜放在该文件系统内；若虚拟磁盘已放 D，则家目录数据也由 D 承载。项目文档保留一个权威副本，实验回填到该目录。[微软文件系统说明](https://learn.microsoft.com/en-us/windows/wsl/filesystems)
3. **练习 → 看结果 → 退出。** 下表的 Linux 命令只在已经就绪的发行版里执行。初期用普通用户；遇到权限问题先读提示。软件包管理器管理发行版工具，venv 中的 pip 管理本项目的 Python 包，两者记录在不同清单。

| 位置与命令 | 作用与预期 | 如何撤回 |
| --- | --- | --- |
| PowerShell：`wsl -d UbuntuResearch` | 打开指定发行版的 shell；名称按实际列表替换 | 在 Linux 输入 `exit` 返回 Windows |
| Linux：`pwd`、`ls -la`、`whoami` | 分别显示当前路径、含隐藏文件与权限的清单、当前用户 | 只读，无需撤回 |
| Linux：`cd /mnt/d/LLM_Workspace/Qwen3-4B`，再 `ls` | 切到项目目录，预期看到 README.md | `cd -` 返回前一目录 |
| Linux：`cat /etc/os-release`、`uname -r`、`df -h .` | 分别显示发行版、内核、当前目录所在卷的余量 | 只读，无需撤回 |
| Linux：`apt-cache policy python3-venv` | Ubuntu 中查看隔离环境工具的安装/候选版本，识别包管理器输出 | 只读，无需撤回 |
| Linux：`nvidia-smi` | 验证 GPU 从 Windows 映射至 WSL；PATH 未命中可查 `/usr/lib/wsl/lib/nvidia-smi` | 只读；异常时先查宿主驱动和 WSL 内核 |
| Linux：`python3 -m venv ~/cognition-venv` | **未来的写操作**。在此前不存在的指定目录创建独立环境；预期有 bin/python | 退出后可保留；确认目录只含这个新环境再单独清理 |
| Linux：`source ~/cognition-venv/bin/activate`，再 `python -m pip --version` | 仅当前 shell 改用该解释器；应显示环境内路径 | `deactivate` 或退出终端 |
| Linux：`export HF_HOME=~/cognition-model-cache` | 设置本次会话的模型缓存根目录，在载入库前生效。先确认家目录所在虚拟磁盘放在目标盘 | 关闭该 shell 即恢复；已有下载文件独立保留 |
| Windows 原生备选：`$env:HF_HOME = 'D:\LLM_Workspace\Qwen3-4B\.cache\huggingface'` | 给当前 PowerShell 及随后启动的进程指定 D 盘缓存 | 关闭该终端。设置变量本身不会下载模型 |

WSL 的 GPU 使用 Windows 宿主 NVIDIA 驱动映射。驱动、框架自带的 CUDA 运行库、用于编译的 CUDA Toolkit 分开记录；WSL 里重装 Linux 显卡驱动会破坏这条路径。首个实验先选官方兼容的 PyTorch 构建，确有编译自定义算子的需求时再配 Toolkit。[NVIDIA 的 WSL 指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) · [PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/) · [Python 隔离环境](https://docs.python.org/3/library/venv.html) · [模型缓存配置](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables)

## 课程三 · 先做 GPU 冒烟测试，再选权重

待隔离环境准备好，先按官方选择器匹配操作系统、Python、GPU 构建与架构支持，记录实际安装命令及版本。以下测试在目标环境的 Python 中逐行运行；只分配一个很小的张量，退出解释器即可释放。

```python
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
x = torch.ones((16, 16), device="cuda")
print((x @ x)[0, 0].item())
```

第一行输出应包含框架版本、框架构建使用的 CUDA 及 True；如果为 False，先停下来查当前解释器、包构建及驱动。第二行应识别 5060 Ti；最后一行应为 16.0，验证计算内核实际执行。把完整输出贴入运行记录。一次浮点矩阵乘法通过后，仍需分别验证目标精度、量化后端、单层隐藏状态与小模块梯度。

**容器课排在上述验证之后。** 容器封装依赖，仍由宿主提供 GPU。先用 `docker version` 看客户端和服务端能否通信；查询本身无副作用。准备复现某项目时按其官方说明固定基础镜像版本或 digest，检查镜像下载盘与大小，再用一次性 GPU 测试容器读取 nvidia-smi，预期容器看见相同显卡。退出后测试容器可自动移除，已拉取镜像仍占存储。实验数据单独挂载，避免只存在容器内。[NVIDIA 容器工作负载示例](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/sample-workload.html)

## 显存和磁盘怎样做预算

权重理论下限（十进制字节）约为参数量 × 每参数位数 / 8。4.0B 的 BF16 权重约 8 GB；8.2B 的 BF16 权重约 16.4 GB，已超过本次空闲显存折算的容量。14B 的理想 4-bit 权重约 7 GB，量化元数据、部分高精度层、运行时、激活、KV 与可训练模块另计。3B–8B 为分精度试验范围，14B Q4 可探索，更大模型可能要卸载到 RAM，须测带宽、速度与换页；单卡容量不保证某个后端可运行。

以 Qwen3-4B 为例，标准 GQA 的 BF16 KV 约为 2 × 36 层 × 8 个 KV 头 × 128 维 × 2 字节 = **144 KiB/token/序列**；batch=1、1024 token 约 144 MiB，仅含 K/V。开启所有层 hidden states、梯度、预分配缓存或较长序列会增加峰值。第一次只取指定层，先测短输入，再递增长度。[官方配置](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/config.json)

| 执行前逐项确认 | 当前情况 / 验收证据 |
| --- | --- |
| 存储预算 | 加总所选权重、临时文件、环境/镜像、数据、保留的检查点和备份；按卷检查。首次只取一个需要的版本。 |
| 许可与版本 | 按资料表对照模型 ID、完整 SHA、许可、精度、文件名与哈希。下载并校验后才写“本地已验证”。 |
| GPU 与框架 | 宿主驱动已查；目标系统内张量乘、量化算子、单次前向、读出与梯度均待测。 |
| 实测负载 | GPU 记录分配/保留峰值及 nvidia-smi；主存记录进程峰值、整机余量、分页。冷/热启动分开。 |
| 备份与恢复 | 将文档、实验配置、事件日志、检查点及校验清单复制到独立物理盘；可再取得的权重保存来源和哈希。先恢复到新目录，比较哈希及下一次预测。 |
| WSL 回退 | 退出 Linux 即可继续 Windows 工作。若要整机迁移，停下正在写实验的进程，保存记录后用微软的 export 流程将发行版归档到有空间的另一盘，再以**新名称和新目录** import，验证文件与实验。删除发行版、改引导或分区须另行确认。 |

备份演练在计划中的发行版和目的地确认后再做。例如 PowerShell 中 `wsl --export UbuntuResearch E:\Backups\UbuntuResearch-YYYYMMDD.tar` 会创建归档；先确认目录存在、文件名未使用及空间充足。`wsl --import UbuntuRestore D:\WSL\UbuntuRestore E:\Backups\UbuntuResearch-YYYYMMDD.tar --version 2` 会创建一份新的发行版；运行前再次检查名称与目录无冲突。用新系统读取检查点、比对哈希并跑一次固定输入，通过后再决定是否保留测试副本。原发行版可直接重新启动。[微软备份与恢复命令](https://learn.microsoft.com/en-us/windows/wsl/basic-commands)
