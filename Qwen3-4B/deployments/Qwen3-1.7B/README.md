# Qwen3-1.7B 本地部署参考

本目录保存工作区相邻 `Qwen3-1.7B` 中的下载器与推理入口快照。用 Windows Python，复制两个脚本到准备存放 1.7B 的目录，再在那里执行 `download.py`。下载器会将权重写入脚本旁的 `model` 目录；`download.py --verify` 可离线复核。推理复用 [4B 的 Python 环境](../../DEPLOYMENT.md)，对复制后的 `run.py` 执行 `--check --max-new-tokens 16` 检查 CUDA，或加 `--device cpu`。普通生成可选 `--mode chat` 与 `--mode completion`。

**来源核验。** 固定官方后训练版 `Qwen/Qwen3-1.7B`，revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`，Apache-2.0。Multi-State RWKV 固定版本的启动脚本只给出作者的本地目录名，未公布权重 revision 或校验值。[模型快照](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) · [上游启动脚本](https://github.com/xiaol/Multi-state-RWKV-online-memory/blob/fdfbf2164068df0ff34f8c1b5a431cbc10105628/experiments/write_clear_read/run_qwen.sh)

**机器实测。** CPU FP32 与 RTX 5060 Ti BF16 的短生成、隐藏状态检查通过。GPU 峰值分配 3.785 GiB。原文补全与聊天使用同一个检查点。此部署未运行上游的记忆模块。[CPU 结果](smoke-cpu.json) · [CUDA 结果](smoke-cuda.json) · [原始权重 SHA-256 清单](MODEL_SHA256SUMS.txt)
