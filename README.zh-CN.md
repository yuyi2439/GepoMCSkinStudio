# GepoMCSkinStudio

[English](README.md) · **简体中文**

GepoMCSkinStudio 为 [Gepo-MCSkin-Pixel-EDM](https://github.com/lopleec/Gepo-MCSkin-Pixel-EDM) 提供了一个在本地运行的网页界面。输入角色描述，就能生成 64×64 的 Minecraft 皮肤，在 3D 模型上预览并下载 PNG。

上游项目由 Lopleec 开发，提供了皮肤生成模型、训练和推理代码。本项目复用上游代码，在此基础上加入了多图并行生成、实时进度和历史画廊。对模型本身感兴趣，可以查看[上游源码](https://github.com/lopleec/Gepo-MCSkin-Pixel-EDM)和[模型介绍](https://huggingface.co/Lopleec/Gepo-MCSkin-Pixel-EDM)。

## 快速开始

首次使用时，具备文件读取和终端操作能力的 AI 助手可以直接读取[安装与调优指南](AI_SETUP_AND_TUNING.md)，完成环境配置、模型下载和显卡调优。

安装完成后运行

```bash
python run.py
```

浏览器会自动打开 [本地工作台](http://127.0.0.1:7860)。

1. 选择一个提示词预设，或自己描述角色的发型、服装和配色。
2. 选择 Steve（宽手臂）或 Alex（细手臂），点击「生成皮肤」或按 `Ctrl + Enter`。首次生成需要加载模型。
3. 在 3D 预览中检查效果，点击「下载 PNG」。之前生成的皮肤可以在画廊里重新打开。

想比较同一段描述的不同效果，可以一次生成最多 4 张。每张使用不同的种子，显存紧张时建议先生成 1 张。

## 常用启动选项

默认自动选择设备和精度，首次生成时加载模型。可按需在 `python run.py` 后追加参数。

| 参数 | 用途 |
| --- | --- |
| `--check` | 检查离线运行所需的主要文件并退出，无需启动服务 |
| `--preload` | 启动时加载模型 |
| `--no-browser` | 跳过自动打开浏览器 |
| `--port 7861` | 修改监听端口 |
| `--text-encoder-device cpu` | 让 CPU 处理提示词，减少显存占用 |
| `--device cpu` | 全程使用 CPU 推理 |
| `--online` | 允许访问 Hugging Face，默认离线 |

运行 `python run.py --help` 查看全部参数。

## 开源协议与致谢

GepoMCSkinStudio 采用 [MIT 协议](LICENSE)。

感谢 [Lopleec](https://github.com/lopleec) 开源 [Gepo-MCSkin-Pixel-EDM](https://github.com/lopleec/Gepo-MCSkin-Pixel-EDM)（MIT，Copyright © 2026 Lopleec），以及 [skinview3d](https://github.com/bs-community/skinview3d) 项目提供的 Minecraft 皮肤 3D 预览功能。
