---
title: Bangla Banglish NLI Explainer
emoji: 🔍
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: 3.12
app_file: app.py
pinned: false
---

# Bangla/Banglish NLI: Comparison of 5 Models + BanglaBERT SHAP

The backend (`app.py`) and the frontend (`static/`) run in the same Space.

## Free deployment (ZeroGPU)

**Requirements:** your Hugging Face account email must be verified, and the account must be more than 30 days old.

### 1. Upload the models to the Hub

Each model is a separate model repo, named `<bangla|banglish>-<key>`.
`<key>` is one of: `banglabert`, `xlmr`, `muril`, `banglabert_base`, `model5`

```bash
pip install -U huggingface_hub
hf auth login
hf upload YOUR_NAME/bangla-banglabert   ./path/to/bangla_banglabert_folder
hf upload YOUR_NAME/banglish-banglabert ./path/to/banglish_banglabert_folder
```

Each folder must contain `config.json`, the weights, and the tokenizer files.

### 2. Create the Space

New Space → SDK: **Gradio** → Hardware: **ZeroGPU**

### 3. Upload the files

From inside this folder:

```bash
hf upload YOUR_NAME/SPACE_NAME . . --repo-type space
```

### 4. Settings → Variables and secrets

- Variable `HUB_USER` = your username
- If the model repos are private, Secret `HF_TOKEN` = a read token

Then restart the Space. The Logs tab will show `loaded ...` / `FAILED ...` for each model.

## Running on your own computer

```bash
pip install -r requirements.txt gradio==6.33.0
python app.py        # http://localhost:7860
```

Put the models in `models/<bangla|banglish>/<key>/` folders.

## Limits

A free account gets only a few minutes of GPU quota per day (5 minutes for logged-in users, 2 minutes for anonymous users). Don't use up the quota by over-testing before a demo or viva.
