"""Run train_production.py on Modal GPUs, one container per task and epoch setting.

Uploads only the files the script reads (the script, its utils, the three data
files and the paper's test-set predictions), installs the Colab notebook's
packages, and writes each run's outputs to the Modal volume "satp-production".

    modal run modal_train.py                 # 3 tasks x (2, 5) epochs, in parallel, on A100s
    modal run modal_train.py --smoke         # quick check with bert-tiny
    modal volume get satp-production / ./production    # download the outputs
"""

import json
from pathlib import Path

import modal

REMOTE = "/root/code-satp"
WORKDIR = f"{REMOTE}/models/classification-models"
# local paths matter only on this machine; inside the container this file sits in /root
HERE = Path(__file__).resolve().parent if modal.is_local() else Path(WORKDIR)
ROOT = HERE.parents[1]

FILES = [
    "models/classification-models/train_production.py",
    "models/classification-models/imbalance-handling/imbalance_handling_strategies.py",
    "data/perpetrator.csv",
    "data/action_type.csv",
    "data/target_type.csv",
    "papers/classification/results/perpetrator_predictions.csv",
    "papers/classification/results/actiontype_test1_predictions.csv",
    "papers/classification/results/targettype_test1_predictions.csv",
]
TASKS = ["perpetrator", "action-type", "target-type"]
EPOCHS = [2, 5]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers>=4.46,<5", "accelerate", "scikit-learn", "scikit-multilearn==0.2.0",
                 "pandas", "numpy", "matplotlib", "seaborn")
    .add_local_dir(HERE / "utils", f"{WORKDIR}/utils", ignore=["__pycache__", "*.pyc"])
)
for f in FILES:
    image = image.add_local_file(ROOT / f, f"{REMOTE}/{f}")

app = modal.App("satp-train-production", image=image)
volume = modal.Volume.from_name("satp-production", create_if_missing=True)


@app.function(gpu="A100-40GB", timeout=3 * 3600, volumes={"/out": volume})
def train(task: str, epochs: int, smoke: bool = False) -> dict:
    import subprocess

    out = "/out/smoke" if smoke else "/out"
    cmd = ["python", "train_production.py", "--task", task, "--out", out, "--epochs", str(epochs)]
    if epochs > 2:
        cmd += ["--patience", "2"]
    if smoke:
        cmd.append("--smoke")
    subprocess.run(cmd, check=True, cwd=WORKDIR)
    volume.commit()
    return json.loads(Path(f"{out}/{task}-{epochs}ep/inference_config.json").read_text())


@app.local_entrypoint()
def main(smoke: bool = False):
    runs = [(t, 3 if smoke else e, smoke) for t in TASKS for e in ([3] if smoke else EPOCHS)]
    for (task, epochs, _), cfg in zip(runs, list(train.starmap(runs, return_exceptions=True))):
        if isinstance(cfg, Exception):
            print(f"{task}-{epochs}ep FAILED: {cfg!r}")
            continue
        v = cfg.get("validation", {})
        print(f"{task}-{epochs}ep  epochs run {v.get('epochs_run')}  "
              f"val {v.get('selection_metric')} {v.get('best_score')}  "
              f"test {cfg.get('test_metrics')}  paper {cfg.get('paper_test_metrics')}")
