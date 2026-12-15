"""Reproduce the paper's Llama-3.1-8B death counts (L4 prompt) on a Modal GPU.

Same code path as death-count-extraction-llms-rare-bin.ipynb: utils.llm_utils.load_causal
(float16, no 4-bit), run_causal_batch (raw-text prompt, greedy, 48 new tokens, inputs up to
1,024 tokens, batches of 16), make_input_l4 and parse_fatalities; transformers 4.57.1, as in
requirements.txt. The paper ran this on Colab on April 4, 2026.

The input files hold SATP text and stay outside the repository: the paper's own outputs,
llama3_8b_l4_{val,test}.csv from Drive (death-counts-rare-bin), which carry the report
text, the hand count and the paper's prediction to compare against.

    modal run models/count-models/modal_llm_repro.py --data ~/Documents/satp-production-models/deaths/paper-llm
Writes modal_llama3_8b_l4_{val,test}.csv next to the inputs and prints the comparison.
Uses the Hugging Face token saved on this machine (Llama is gated) for this run only.

Result, December 13, 2026 (A10G, float16): every count identical to the paper's run on both
validation and test (859 each; MAE 0.086 and 0.107, 6+ exact 84.2% and 89.5%); raw outputs
differ only in the text generated after the answer (96.5% and 98.6% identical).
Hosted chat APIs did not reproduce it: the same model and prompt sent as a chat message
through the Hugging Face router (DeepInfra, CoreWeave) gave T5-routed validation MAE 0.093
and 0.100 instead of 0.084, so the raw-text prompt matters for this 8B model.
"""

from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent if modal.is_local() else Path("/root/count-models")
GPU = "A10G"

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "transformers==4.57.1", "accelerate", "pandas", "numpy",
                      "scikit-learn", "huggingface_hub", "sentencepiece")
         .add_local_dir(HERE / "utils", "/root/count-models/utils", ignore=["__pycache__", "*.pyc"]))
app = modal.App("satp-llm-repro", image=image)

if modal.is_local():
    from huggingface_hub import get_token
    hf_secret = modal.Secret.from_dict({"HF_TOKEN": get_token() or ""})
else:
    hf_secret = modal.Secret.from_dict({})


@app.function(gpu=GPU, timeout=3600, secrets=[hf_secret])
def run(texts):
    import os
    import sys
    sys.path.insert(0, "/root/count-models")
    import torch
    from utils.llm_utils import load_causal, make_input_l4, parse_fatalities, run_causal_batch
    tok, mdl = load_causal("meta-llama/Meta-Llama-3.1-8B-Instruct", token=os.environ["HF_TOKEN"])
    outs = run_causal_batch(tok, mdl, texts, max_new_tokens=48, max_input_tokens=1024,
                            prompt_fn=make_input_l4, show_progress=False)
    return {"outputs": outs, "predictions": [parse_fatalities(o) for o in outs],
            "gpu": torch.cuda.get_device_name(0), "dtype": str(mdl.dtype)}


@app.local_entrypoint()
def main(data: str):
    import numpy as np
    import pandas as pd

    folder = Path(data).expanduser()
    splits = ["val", "test"]
    frames = {s: pd.read_csv(folder / f"llama3_8b_l4_{s}.csv") for s in splits}
    results = list(run.map([frames[s]["incident_summary"].tolist() for s in splits]))
    for split, res in zip(splits, results):
        d = frames[split]
        d["modal_raw"] = res["outputs"]
        d["modal_prediction"] = res["predictions"]
        d.drop(columns=["incident_summary"]).to_csv(folder / f"modal_llama3_8b_l4_{split}.csv", index=False)
        y, ours, theirs = d.total_fatalities.to_numpy(), d.modal_prediction.to_numpy(), d.prediction.to_numpy()
        six = y >= 6
        print(f"\n{split} ({res['gpu']}, {res['dtype']}): {len(d)} reports")
        print(f"  same count as the paper's run: {np.mean(ours == theirs):.1%}; "
              f"same raw output: {np.mean(d.modal_raw.str.strip() == d.raw_output.astype(str).str.strip()):.1%}")
        for name, p in [("paper's run", theirs), ("this run", ours)]:
            print(f"  {name:12s} MAE {np.abs(p - y).mean():.3f}  exact {np.mean(p == y):.3f}  "
                  f"6+ exact {np.mean(p[six] == y[six]):.3f}")
