# GepoMCSkinStudio

**English** · [简体中文](README.zh-CN.md)

GepoMCSkinStudio is a local web interface for [Gepo-MCSkin-Pixel-EDM](https://github.com/lopleec/Gepo-MCSkin-Pixel-EDM). Describe a character, generate a 64×64 Minecraft skin, preview it in 3D, and download it as a PNG.

Lopleec’s [upstream project](https://github.com/lopleec/Gepo-MCSkin-Pixel-EDM) provides the model and the training and inference code. GepoMCSkinStudio adds parallel batch generation, live progress updates, and a gallery of past results. See the [model card](https://huggingface.co/Lopleec/Gepo-MCSkin-Pixel-EDM) for details.

## Quick start

An AI assistant with file and terminal access can follow the [setup and tuning guide](AI_SETUP_AND_TUNING.md) to configure the environment, download the models, and tune GPU settings. The guide is in Simplified Chinese.

Once setup is complete, run

```bash
python run.py
```

Your browser will open the [local workspace](http://127.0.0.1:7860) automatically.

1. Choose a prompt preset or describe your character’s hairstyle, outfit, and colors.
2. Select Steve (wide arms) or Alex (slim arms). Click **Generate skin** or press `Ctrl + Enter`. The model loads on the first request.
3. Check the 3D preview and click **Download PNG**. You can reopen previous skins from the gallery.

To compare variations of the same prompt, generate up to four skins at once. Each uses a different seed. If GPU memory is limited, start with one skin.

## Launch options

By default, the app selects the device and precision automatically and loads the model on the first request. Append any of these options to `python run.py`.

| Option | Purpose |
| --- | --- |
| `--check` | Check for the main files needed for offline use and exit without starting the server |
| `--preload` | Load the model at startup |
| `--no-browser` | Skip opening the browser |
| `--port 7861` | Change the port to 7861 |
| `--text-encoder-device cpu` | Encode prompts on the CPU to reduce GPU memory use |
| `--device cpu` | Run inference entirely on the CPU |
| `--online` | Allow access to Hugging Face. The app runs offline by default |

Run `python run.py --help` for the full list of options.

## License and acknowledgments

GepoMCSkinStudio is available under the [MIT License](LICENSE).

Thanks to [Lopleec](https://github.com/lopleec) for releasing [Gepo-MCSkin-Pixel-EDM](https://github.com/lopleec/Gepo-MCSkin-Pixel-EDM) (MIT, Copyright © 2026 Lopleec) and to the [skinview3d](https://github.com/bs-community/skinview3d) team for the 3D Minecraft skin viewer.
