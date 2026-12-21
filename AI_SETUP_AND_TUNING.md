# 安装与显卡调优指南

## 1. 检查环境

根据用户要运行发布包、从源码启动还是打包分发，按需检查 Python、uv、Git、Node.js、pnpm 和 npm。只构建前端时，直接看第 2 节的前端说明。

复用兼容的 Python 环境。新建环境时使用 Python 3.12，与上游保持一致。使用 uv 时可运行 `uv venv --python 3.12 .venv`。用户指定其他版本时，先确认依赖兼容性。

以下命令默认在项目根目录执行，`python` 指所选环境的解释器。

运行 `python run.py --check` 检查离线运行所需的主要文件。退出码 1 时按 JSON 中的 `missing` 补齐缺失项。退出码 0 只表示文件已找到，仍需校验权重并验证实际生成。

下载缓慢时可使用已有代理或可信镜像。若浏览器能下载而终端超时，检查下载工具是否沿用了系统代理。Windows 下可查看 `ProxyEnable` 和 `ProxyServer`。

## 2. 准备上游源码和前端

### 上游源码

缺少[上游源码](https://github.com/lopleec/Gepo-MCSkin-Pixel-EDM)时，可用 Git 克隆到 `vendor/Gepo-MCSkin-Pixel-EDM/`，或运行 `python -m server.vendor_manager download`。已有部分文件时先运行 `python -m server.vendor_manager status` 查看缺失项，注意 `download` 会替换整个上游目录。

### 前端

只需启动且已有 `web/dist/index.html` 时，跳过构建，无需安装 Node.js。

需要构建时，沿用项目的 `pnpm-lock.yaml`。

```bash
pnpm --dir web install --frozen-lockfile
pnpm --dir web run build
```

也可以用 npm 执行相同步骤，安装时加 `--no-package-lock` 避免生成第二份锁文件。制作发布包时包含完整的 `web/dist/`。

## 3. 安装推理和服务依赖

确认推理设备。使用 NVIDIA 显卡时，用 `nvidia-smi` 查看型号、显存和驱动版本。

按上游 `vendor/Gepo-MCSkin-Pixel-EDM/trainer/requirements.txt` 的版本要求，先从 PyTorch 官方索引安装与设备和驱动匹配的版本。再用 pip 或 uv pip 安装上游其余依赖和项目的 [requirements.txt](requirements.txt)。

安装完成后检查实际加载的 PyTorch 版本、CUDA 构建和可用设备。若预期使用 NVIDIA 显卡但 `torch.version.cuda` 为 `None`，检查是否误装了 CPU 版。

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## 4. 下载并校验模型

从 Hugging Face 补齐缺失文件并校验权重。若 `huggingface_hub` 或 `hf-xet` 在代理下长时间停在 0 字节，可改用 `curl -L -C - -o <目标文件> <下载地址>` 断点续传。

1. **Gepo U-Net**（`Lopleec/Gepo-MCSkin-Pixel-EDM`）
   - 下载 `ema_unet/*`、`tokenizer/*`、`training_config.yaml`、`LICENSE`、`README.md` 到 `models/Gepo-MCSkin-Pixel-EDM/`
   - 校验 `ema_unet/diffusion_pytorch_model.safetensors` 的 SHA-256：
     `7674a690e80cbbc214e18744918db2062b7914fb9a906d35d0517a8c81095436`
2. **CLIP ViT-L/14**（`openai/clip-vit-large-patch14`，revision `32bd64288804d66eefd0ccbe215aa642df71cc41`）
   - 缓存到 `models/hf_cache/hub/models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41/`（至少包含 `config.json` 与 `model.safetensors`）
   - 校验 `model.safetensors` 的 SHA-256：
     `a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb`

## 5. 验证首次生成

再次运行 `python run.py --check`，通过后用 `python run.py` 启动。选择网页预设生成一张皮肤，检查 3D 预览、PNG 下载和刷新后的画廊记录。向用户提供启动命令和验证结果。

## 6. 按需调优

测速前提醒用户暂停游戏、录屏等高负载程序。Windows 下部分游戏可能不会出现在 `nvidia-smi` 进程列表中，还要检查 GPU 利用率和显存占用。

```bash
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv
```

以默认设置下单张 40 步的耗时和峰值显存为基准，区分首次加载和模型常驻后的耗时。固定提示词、种子和步数，每次只改一项。

| 现象 | 测试方法 |
| --- | --- |
| 显存紧张 | 先降到单张生成。显存低于 4 GiB 时，可对比 `--text-encoder-device cpu` 和 `cuda`。每批只需编码一次文本，放在 CPU 上能为 U-Net 腾出显存。 |
| 生成慢或出现异常图像 | 对比 `--dtype fp32` 和设备支持的 `bf16`。必要时用临时脚本测单次前向耗时，并用 `torch.isfinite` 检查输出，测完清理脚本。EDM 采样初始噪声较大（`sigma_max=80`），纯 FP16 可能溢出。 |
| 希望提高批量生成速度 | 依次测试 1、2、4 张，比较平均每张耗时和峰值显存。CFG 合并前向时输入批量为生成张数的两倍，留意 Windows 共享显存换页造成的降速。 |

向用户提供实测有效的启动命令、单张 40 步耗时和显存占用。若只想快速预览，可在网页尝试 18–20 步。
