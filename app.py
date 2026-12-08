
import os

# ZeroGPU must be imported before torch
import spaces
gpu = spaces.GPU

from pathlib import Path

import numpy as np
import shap
import torch
import gradio as gr

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)


# ==========================================
# MODEL CONFIGURATION
# ==========================================

MODELS = [
    {"key": "banglabert", "name": "BanglaBERT", "main": True},
    {"key": "xlmr", "name": "XLM-RoBERTa", "main": False},
    {"key": "muril", "name": "MuRIL", "main": False},
    {"key": "banglishbert", "name": "BanglishBERT", "main": False},
    {"key": "mbert", "name": "mBERT", "main": False},
]

MAIN = next(m for m in MODELS if m["main"])

FOLDER = {
    "Bangla": "bangla",
    "Banglish": "banglish",
}

LABELS = [
    "Entailment",
    "Neutral",
    "Contradiction",
]

MAX_LEN = 128
MAX_WORDS = 40
NSAMPLES = 200

BASE = Path(__file__).parent
MODELS_DIR = Path(os.getenv("MODELS_DIR", BASE / "models"))

HUB_USER = os.getenv("HUB_USER", "Prarona")

# ZeroGPU CUDA emulation makes this true during Space startup.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ==========================================
# MODEL LOADING
# ==========================================

def load(script, key):

    if HUB_USER:
        path = f"{HUB_USER}/{FOLDER[script]}-{key}"

    else:
        p = MODELS_DIR / FOLDER[script] / key

        if not (p / "config.json").exists():
            raise FileNotFoundError(
                f"Model not found: {p}"
            )

        path = str(p)

    tok = AutoTokenizer.from_pretrained(path)

    model = AutoModelForSequenceClassification.from_pretrained(
        path,
        dtype=torch.float32,
    )

    model = model.to(DEVICE).eval()

    return tok, model


# Load all 10 models at startup.
LOADED = {}
ERRORS = {}

for script in FOLDER:

    for item in MODELS:

        key = (script, item["key"])

        try:
            LOADED[key] = load(script, item["key"])

            print(
                "loaded",
                script,
                item["key"],
            )

        except Exception as e:

            ERRORS[key] = str(e)[:200]

            print(
                "FAILED",
                script,
                item["key"],
                "->",
                e,
            )


# ==========================================
# LABEL MAPPING
# ==========================================

def label_names(model):

    n = model.config.num_labels

    names = [
        model.config.id2label[i]
        for i in range(n)
    ]

    if all(x.startswith("LABEL_") for x in names):
        names = LABELS[:n]

    return [
        x.capitalize()
        for x in names
    ]


# ==========================================
# MODEL PREDICTION
# ==========================================

def run(tok, model, premises, hyps):

    enc = tok(
        premises,
        hyps,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
    ).to(model.device)

    with torch.no_grad():

        logits = model(**enc).logits

        probs = torch.softmax(logits, dim=-1)

    return probs.cpu().numpy()


# ==========================================
# INPUT VALIDATION
# ==========================================

def check(script, hypothesis):

    if script not in FOLDER:
        raise gr.Error(
            "Script must be Bangla or Banglish"
        )

    if not hypothesis.strip():
        raise gr.Error(
            "Hypothesis cannot be empty"
        )


# ==========================================
# COMPARE FIVE MODELS
# ==========================================

def predict_all(script, premise, hypothesis):

    results = []

    for item in MODELS:

        result = dict(item)

        key = (script, item["key"])

        try:

            if key not in LOADED:
                raise RuntimeError(
                    ERRORS.get(key, "Model not loaded")
                )

            tok, model = LOADED[key]

            probs = run(
                tok,
                model,
                [premise],
                [hypothesis],
            )[0]

            labels = label_names(model)

            result["label"] = labels[
                int(probs.argmax())
            ]

            result["probs"] = {
                label: float(prob)
                for label, prob in zip(labels, probs)
            }

        except Exception as e:

            result["error"] = str(e)[:200]

        results.append(result)

    return {
        "script": script,
        "results": results,
    }


# ==========================================
# SHAP EXPLANATION - BANGLABERT
# ==========================================

def shap_main(script, premise, hypothesis):

    key = (script, MAIN["key"])

    tok, model = LOADED[key]

    labels = label_names(model)

    pw = premise.split()
    hw = hypothesis.split()

    n = len(pw) + len(hw)
    npw = len(pw)

    full = run(
        tok,
        model,
        [premise],
        [hypothesis],
    )[0]

    pred = int(full.argmax())

    def build(mask):

        p = " ".join(
            word
            for word, value in zip(pw, mask[:npw])
            if value > 0.5
        )

        h = " ".join(
            word
            for word, value in zip(hw, mask[npw:])
            if value > 0.5
        )

        return p, h

    def f(masks):

        masks = np.atleast_2d(masks)

        output = []

        for i in range(0, len(masks), 16):

            batch = masks[i:i + 16]

            pairs = [
                build(mask)
                for mask in batch
            ]

            ps, hs = zip(*pairs)

            values = run(
                tok,
                model,
                list(ps),
                list(hs),
            )[:, pred]

            output.append(values)

        return np.concatenate(output)

    explainer = shap.KernelExplainer(
        f,
        np.zeros((1, n)),
    )

    shap_values = explainer.shap_values(
        np.ones((1, n)),
        nsamples=NSAMPLES,
        silent=True,
    )

    values = np.array(shap_values).reshape(-1)[:n]

    words = (
        [("premise", word) for word in pw]
        +
        [("hypothesis", word) for word in hw]
    )

    return {
        "script": script,
        "model": MAIN["name"],
        "label": labels[pred],

        "probs": {
            label: float(prob)
            for label, prob in zip(labels, full)
        },

        "tokens": [
            {
                "part": part,
                "t": word,
                "v": float(value),
            }
            for (part, word), value in zip(words, values)
        ],
    }


# ==========================================
# GRADIO SERVER
# ==========================================

app = gr.Server()


# ==========================================
# COMPARE API
# ==========================================

@app.api(name="compare")
@gpu(duration=30)
def compare(script: str, premise: str, hypothesis: str) -> dict:

    check(script, hypothesis)

    return predict_all(
        script,
        premise,
        hypothesis,
    )


# ==========================================
# SHAP API
# ==========================================

@app.api(name="explain")
@gpu(duration=60)
def explain(script: str, premise: str, hypothesis: str) -> dict:

    check(script, hypothesis)

    key = (script, MAIN["key"])

    if key not in LOADED:
        raise gr.Error(
            ERRORS.get(key, "BanglaBERT not loaded")
        )

    n = (
        len(premise.split())
        +
        len(hypothesis.split())
    )

    if n > MAX_WORDS:

        raise gr.Error(
            f"SHAP supports maximum {MAX_WORDS} words. "
            f"Current words: {n}"
        )

    return shap_main(
        script,
        premise,
        hypothesis,
    )


# ==========================================
# STATIC FRONTEND
# ==========================================

app.mount(
    "/static",
    StaticFiles(directory=BASE / "static"),
    name="static",
)


@app.get("/")
def home():

    return FileResponse(
        BASE / "static" / "index.html"
    )


# ==========================================
# START SERVER
# ==========================================

if __name__ == "__main__":

    app.launch()
