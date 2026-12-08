# Google Colab Non-WebUI Stable Diffusion XL Inpainting

A lightweight, streamlined Google Colab notebook focused exclusively on **Stable Diffusion XL Inpainting**, adapted from [ZicoDiegoRR/stable-diffusion-xl-colab-ui](https://github.com/ZicoDiegoRR/stable-diffusion-xl-colab-ui).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rashomakuin/stable-diffusion-xl-colab-ui/blob/stable-diffusion-v1/stable_diffusion.ipynb)

## Features Overview
- **Dedicated Inpainting Pipeline:** Uses Diffusers, Transformers, and Compel for Stable Diffusion XL inpainting with prompt weighting.
- **Curated Default Models:** Preconfigured with 2 default SDXL models (`ponyDiffusionV6XL_v6StartWithThisOne` and `waiIllustriousSDXL_v140`), plus support for loading custom checkpoints and VAEs via direct URLs or Hugging Face repositories.
- **Interactive Mask Canvas (`IPyCanvas`):** Draw your own inpainting mask directly inside Colab, or upload/link an existing mask image. *(Note: `IPyCanvas` may occasionally be slow or unstable depending on browser and image size.)*
- **Full Generation Control:** Adjust resolution, steps, CFG scale, clip skip, inpainting strength, batch size, seed, and schedulers (DPM++, Euler, Karras, V-Prediction, SGMUniform, Zero SNR).
- **Local Runtime Storage Only:** Does not connect to or save files in Google Drive. All outputs and temporary files stay inside the temporary Colab session (`/content`) and are automatically cleared when the runtime disconnects.
- **Token Support:** Optional CivitAI and Hugging Face token fields for downloading gated or restricted models. **Never share your tokens with anyone.**
- **Fast & Lightweight Setup:** Stripped down to two cells and minimal dependencies for quick startup on Colab T4 GPUs.

## Quick Start
No local installation is needed—just open the notebook in Google Colab:

**Link:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rashomakuin/stable-diffusion-xl-colab-ui/blob/stable-diffusion-v1/stable_diffusion.ipynb)

1. Make sure a GPU runtime is enabled (`Runtime > Change runtime type > T4 GPU`).
2. Run **Cell 1** to clone the repository and install dependencies.
3. Run **Cell 2** to launch the Inpainting UI.

## Usage & Disclaimer
- This tool is intended for artistic purposes and creative image editing.
- **Use responsibly.** Creating deepfakes or using this tool for malicious or harmful activities is strictly prohibited.
- NSFW generation is not blocked by a safety checker; use it at your own risk.

## Feature Table
<details>
<summary>Click here</summary>

| # | Feature |
|---|---|
| 1. | Stable Diffusion XL Inpainting pipeline (`StableDiffusionXLInpaintPipeline`) with custom VAE support |
| 2. | Interactive `IPyWidgets` interface |
| 3. | Built-in `IPyCanvas` mask editor with brush size, undo, clear, and mask preview |
| 4. | Direct image/mask upload and local path or URL loading |
| 5. | 2 default checkpoint selections (`ponyDiffusionV6XL_v6StartWithThisOne` and `waiIllustriousSDXL_v140`) |
| 6. | Custom checkpoint and VAE downloads via direct URL or Hugging Face repo ID |
| 7. | URL caching (`urls.json`) and combobox selection for previously used checkpoints and VAEs |
| 8. | Corrupted-download detection and automatic cleanup |
| 9. | Prompt weighting powered by `Compel` |
| 10. | Multiple schedulers with Karras, V-Prediction, SGMUniform, and Zero Terminal SNR options |
| 11. | Reset button to restore default inpainting parameters |
| 12. | CivitAI and Hugging Face token support |
| 13. | Local Colab storage (`/content`) with no Google Drive integration |
| 14. | Batch generation support *(multiple images per run require higher VRAM and may exceed T4 limits)* |

</details>

## Preview
<details>
<summary>Inpainting</summary>

<br>
Settings:

![inpaint](docs/inpaint.jpg)

<br>
Canvas:

![canvas](docs/canvas.jpg)

</details>

## Token Saving (Optional — Current Session Only)
By default, this notebook does not persist your Hugging Face or CivitAI tokens. If you want to preload them into the current temporary Colab session without typing them into the UI each time, you can run the following snippet in a new cell before starting the UI:

> [!CAUTION]
> **Never commit or share a notebook containing your personal tokens.** Tokens stored in `/content` exist only for the duration of your active Colab session.

