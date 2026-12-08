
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

### 1. Models

The 10 trained models are hosted in separate public Hugging Face repositories under the username `Prarona`.

### 2. Create the Space

New Space → SDK: **Gradio** → Hardware: **ZeroGPU**

### 3. Upload the application files

Upload `app.py`, `requirements.txt`, `README.md`, `.gitignore`, and the `static/` folder.

### 4. Settings → Variables and secrets

- Variable `HUB_USER` = `Prarona` (the application already uses this as its default).

Then restart the Space. Check the Logs tab for model loading messages.

## Running on your own computer

```bash
pip install -r requirements.txt
python app.py
```

## Limits

Free ZeroGPU accounts have limited daily GPU usage. Avoid unnecessary repeated testing before a demo or viva.
