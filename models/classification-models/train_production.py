"""Retrain the production SATP classifiers (ConfliBERT) with the paper's settings and test sets.

The paper's fine-tuned weights were never saved (checkpoints went to Colab's local disk), so this script
rebuilds the three models the app serves, with the settings and test sets of the classification paper
(papers/classification), so that the paper's test scores describe the served models:

  perpetrator   single-label. Split as in perpetrator.ipynb (deterministic: 80/10/10, stratified, seed 42).
                2 epochs, batch 32, max length 128, best checkpoint on validation weighted F1.
  action-type   multi-label, baseline. create_fixed_splits() after np.random.seed(42), which reproduces the
                paper's 986 test incidents. 2 epochs, batch 16, max length 512, best checkpoint on micro F1.
  target-type   multi-label, weighted sampling (the paper's "weighted_sampler_tuned"). The test set is pinned to
                the paper's 982 incidents (its split does not reproduce); validation is drawn from the rest as
                create_fixed_splits() does. Best checkpoint on macro PR-AUC; then one temperature fit on
                validation and one threshold for micro F1 (calibrate_and_tune_thresholds).

Each run writes OUT/<task>/:
  model and tokenizer files   save_pretrained(), with label names in config.json
  inference_config.json       labels, max length, temperature, threshold, how to decide, split sizes,
                              test metrics next to the paper's
  test_predictions.csv        probabilities and predictions for the test set (row numbers, no text)
  split_indices.json          rows of data/<task>.csv in train, validation and test

Run from models/classification-models/ (on Colab, after cloning the repository):
  python train_production.py --task perpetrator --out /content/drive/MyDrive/colab/satp-results/production
  python train_production.py --task perpetrator --out /tmp/smoke --smoke    # tiny model, few rows, CPU check

--epochs (default 2, as in the paper) and --patience (early stopping on the validation metric each task already
uses to pick its checkpoint) try longer training, as planned in papers/classification/notes/rerun-recommendations.md:
  python train_production.py --task target-type --out ... --epochs 5 --patience 2
Outputs go to OUT/<task>-<epochs>ep/, so runs with different epochs sit side by side; choose between them by
validation score (inference_config.json, "validation"), not by test score.
"""

import argparse
import json
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, EarlyStoppingCallback, Trainer,
                          TrainingArguments)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "papers" / "classification" / "results"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "imbalance-handling"))

CONFLIBERT = "snowood1/ConfliBERT-scr-cased"
SMOKE_MODEL = "prajjwal1/bert-tiny"
SEED = 42

ACTION_LABELS = ["armed_assault", "arrest", "bombing", "infrastructure", "surrender", "seizure", "abduction"]
TARGET_LABELS = ["civilians", "maoist", "government_officials", "security", "private_property", "mining_company",
                 "government_infrastructure", "non_maoist_armed_group", "no_target"]

# The paper's test scores for these exact configurations (results CSVs in papers/classification/results)
PAPER = {
    "perpetrator": {"accuracy": 0.9516, "f1_macro": 0.9066, "f1_weighted": 0.9513},
    "action-type": {"micro_f1": 0.9416},
    "target-type": {"micro_f1": 0.8586, "macro_f1": 0.7857},
}


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def early_stopping(patience):
    """Add early stopping to every Trainer built inside this block, including those built by the utils functions,
    which make their own Trainer. They already evaluate and save each epoch and keep the best checkpoint."""
    if not patience:
        yield
        return
    original = Trainer.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.add_callback(EarlyStoppingCallback(early_stopping_patience=patience))

    Trainer.__init__ = init
    try:
        yield
    finally:
        Trainer.__init__ = original


def validation_record(trainer):
    s = trainer.state
    return {"selection_metric": trainer.args.metric_for_best_model, "best_score": s.best_metric,
            "best_checkpoint": s.best_model_checkpoint, "epochs_run": s.epoch}


def paper_test_rows(pred_file):
    """Rows of the data file in the paper's test set for ConfliBERT at the full training fraction."""
    p = pd.read_csv(RESULTS / pred_file)
    p = p[(p["model"] == CONFLIBERT) & (p["fraction"] == 1.0)]
    return p["original_idx"].tolist()


# --- perpetrator (single-label) -----------------------------------------------------------------------------

class SingleLabelDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts, self.labels, self.tokenizer, self.max_length = texts, labels, tokenizer, max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tokenizer(self.texts[i], max_length=self.max_length, padding="max_length", truncation=True,
                             return_tensors="pt")
        item = {k: v.squeeze() for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[i], dtype=torch.long)
        return item


def perpetrator_splits():
    """perpetrator.ipynb's cleaning and split, carrying each incident's row in perpetrator.csv along."""
    df = pd.read_csv(DATA / "perpetrator.csv")
    df = df[["incident_summary", "perpetrator"]].copy()
    df["row"] = df.index
    df = df.dropna(subset=["incident_summary", "perpetrator"])
    df = df.drop_duplicates(subset=["incident_summary", "perpetrator"])
    df["incident_summary"] = df["incident_summary"].str.strip()
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    train, temp = train_test_split(df, test_size=0.2, stratify=df["perpetrator"], random_state=SEED)
    val, test = train_test_split(temp, test_size=0.5, stratify=temp["perpetrator"], random_state=SEED)
    train = train.sample(n=len(train), random_state=SEED)  # run_all_experiments_and_save() at fraction 1.0

    paper = pd.read_csv(RESULTS / "perpetrator_predictions.csv")
    paper = paper[(paper["model"] == CONFLIBERT) & (paper["fraction"] == 1.0)]
    same = list(paper["incident_summary"]) == list(test["incident_summary"])
    print(f"perpetrator test set: {len(test)} incidents; same as the paper's ({len(paper)}): {same}")
    if not same:
        raise SystemExit("The perpetrator split no longer reproduces the paper's test set; stopping.")
    return train, val, test


def train_perpetrator(out, model_name, smoke, epochs, patience):
    train, val, test = perpetrator_splits()
    if smoke:
        train, val, test = train.head(64), val.head(32), test.head(32)
    seed_all()
    labels = list(train["perpetrator"].unique())  # same label order as the notebook
    label2id = {l: i for i, l in enumerate(labels)}
    max_length, batch = (64, 8) if smoke else (128, 32)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=label2id)

    def ds(d):
        return SingleLabelDataset(d["incident_summary"].tolist(), d["perpetrator"].map(label2id).tolist(),
                                  tokenizer, max_length)

    def metrics(eval_pred):
        logits, y = eval_pred
        pred = logits.argmax(axis=1)
        return {"accuracy": accuracy_score(y, pred),
                "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
                "f1_weighted": f1_score(y, pred, average="weighted", zero_division=0)}

    args = TrainingArguments(  # as in perpetrator.ipynb (learning rate and weight decay left at their defaults)
        output_dir="./model_output", num_train_epochs=epochs, per_device_train_batch_size=batch,
        per_device_eval_batch_size=batch, eval_strategy="epoch", save_strategy="epoch", logging_steps=10,
        report_to="none", load_best_model_at_end=True, metric_for_best_model="eval_f1_weighted",
        greater_is_better=True, save_total_limit=2, seed=SEED, data_seed=SEED)
    with early_stopping(patience):
        trainer = Trainer(model=model, args=args, train_dataset=ds(train), eval_dataset=ds(val),
                          compute_metrics=metrics)
    trainer.train()

    out_test = trainer.predict(ds(test))
    probs = torch.softmax(torch.tensor(out_test.predictions), dim=1).numpy()
    y, pred = out_test.label_ids, probs.argmax(axis=1)
    test_metrics = metrics((out_test.predictions, y))
    test_metrics["per_label"] = classification_report(y, pred, labels=range(len(labels)), target_names=labels,
                                                      output_dict=True, zero_division=0)
    preds = pd.DataFrame({"row": test["row"].values, "true": [labels[i] for i in y],
                          "pred": [labels[i] for i in pred]})
    for i, l in enumerate(labels):
        preds[f"prob_{l}"] = probs[:, i]

    save(out, trainer, tokenizer, preds, test_metrics,
         split={"train": train["row"].tolist(), "validation": val["row"].tolist(), "test": test["row"].tolist()},
         config={"problem_type": "single_label_classification", "labels": labels, "max_length": max_length,
                 "decision": "softmax over logits; the label with the highest probability",
                 "data_file": "data/perpetrator.csv"},
         task="perpetrator", model_name=model_name, smoke=smoke)


# --- action type and target type (multi-label) --------------------------------------------------------------

def multilabel_metrics(y, pred, labels):
    return {"micro_f1": f1_score(y, pred, average="micro", zero_division=0),
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "subset_accuracy": accuracy_score(y, pred),
            "per_label": classification_report(y, pred, target_names=labels, output_dict=True, zero_division=0)}


def multilabel_preds(rows, y, probs, pred, labels):
    preds = pd.DataFrame({"row": rows})
    for i, l in enumerate(labels):
        preds[f"true_{l}"], preds[f"pred_{l}"], preds[f"prob_{l}"] = y[:, i], pred[:, i], probs[:, i]
    return preds


def check_test(test_rows, paper_rows, task):
    same = set(test_rows) == set(paper_rows)
    print(f"{task} test set: {len(test_rows)} incidents; same as the paper's ({len(paper_rows)}): {same}")
    if not same:
        raise SystemExit(f"The {task} split does not reproduce the paper's test set; stopping.")


def train_action(out, model_name, smoke, epochs, patience):
    from utils.multilabel_utils import create_fixed_splits, train_transformer_model

    df = pd.read_csv(DATA / "action_type.csv")
    np.random.seed(SEED)  # IterativeStratification draws from NumPy's global generator
    train, val, test = create_fixed_splits(df, ACTION_LABELS, test_size=0.1, val_size=0.111)
    check_test(test.index, paper_test_rows("actiontype_test1_predictions.csv"), "action-type")
    split = {"train": train.index.tolist(), "validation": val.index.tolist(), "test": test.index.tolist()}
    if smoke:
        train, val, test = train.head(64), val.head(32), test.head(32)
    max_len, batch = (64, 8) if smoke else (512, 16)

    with early_stopping(patience):
        trainer, _, pred_df = train_transformer_model(model_name, train, val, test, max_len=max_len,
                                                      batch_size=batch, epochs=epochs, seed=SEED)
    y = pred_df[[f"true_{l}" for l in ACTION_LABELS]].values.astype(int)
    probs = pred_df[[f"prob_{l}" for l in ACTION_LABELS]].values
    pred = (probs > 0.5).astype(int)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    save(out, trainer, tokenizer, multilabel_preds(test.index, y, probs, pred, ACTION_LABELS),
         multilabel_metrics(y, pred, ACTION_LABELS), split=split,
         config={"problem_type": "multi_label_classification", "labels": ACTION_LABELS, "max_length": max_len,
                 "temperature": 1.0, "threshold": 0.5,
                 "decision": "sigmoid(logit / temperature) > threshold, for each label",
                 "data_file": "data/action_type.csv"},
         task="action-type", model_name=model_name, smoke=smoke)


def target_splits():
    """The paper's test set; validation drawn from the rest as create_fixed_splits() draws it."""
    from skmultilearn.model_selection import IterativeStratification

    df = pd.read_csv(DATA / "target_type.csv")[["incident_summary"] + TARGET_LABELS]
    paper_rows = paper_test_rows("targettype_test1_predictions.csv")
    shuffled = df.sample(frac=1, random_state=SEED)
    test = df.loc[paper_rows]
    rest = shuffled.drop(index=paper_rows)
    np.random.seed(SEED)
    strat = IterativeStratification(n_splits=2, order=1, sample_distribution_per_fold=[1 - 0.111, 0.111])
    val_idx, train_idx = next(strat.split(rest["incident_summary"].values, rest[TARGET_LABELS].values))
    train, val = rest.iloc[train_idx], rest.iloc[val_idx]
    check_test(test.index, paper_rows, "target-type")
    return train, val, test


def train_target(out, model_name, smoke, epochs, patience):
    from imbalance_handling_strategies import calibrate_and_tune_thresholds
    from utils.multilabel_utils import MultiLabelDataset
    from utils.strategy_experiments import train_with_weighted_sampler

    train, val, test = target_splits()
    split = {"train": train.index.tolist(), "validation": val.index.tolist(), "test": test.index.tolist()}
    print(f"target-type split: train {len(train)}, validation {len(val)}, test {len(test)}")
    if smoke:
        train, val, test = train.head(64), val.head(128), test.head(32)
    max_len, batch = (64, 8) if smoke else (512, 16)

    with early_stopping(patience):
        trainer, _, _ = train_with_weighted_sampler(model_name, train, val, test, max_len=max_len,
                                                    batch_size=batch, epochs=epochs, seed=SEED)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def ds(d):
        return MultiLabelDataset(d["incident_summary"].tolist(), d[TARGET_LABELS].values, tokenizer, max_len)

    cal = calibrate_and_tune_thresholds(trainer, ds(val), ds(test), TARGET_LABELS, objective="micro",
                                        max_temp_iter=50, verbose=True)
    temperature, threshold = float(cal["temperature"]), float(np.unique(cal["thresholds"])[0])
    y = test[TARGET_LABELS].values.astype(int)
    probs = cal["calibrated_probs"]
    pred = (probs >= threshold).astype(int)
    save(out, trainer, tokenizer, multilabel_preds(test.index, y, probs, pred, TARGET_LABELS),
         multilabel_metrics(y, pred, TARGET_LABELS), split=split,
         config={"problem_type": "multi_label_classification", "labels": TARGET_LABELS, "max_length": max_len,
                 "temperature": temperature, "threshold": threshold,
                 "decision": "sigmoid(logit / temperature) >= threshold, for each label",
                 "strategy": "weighted sampling; temperature and threshold tuned on validation (micro F1)",
                 "data_file": "data/target_type.csv"},
         task="target-type", model_name=model_name, smoke=smoke)


# --- saving ---------------------------------------------------------------------------------------------------

def save(out, trainer, tokenizer, preds, test_metrics, split, config, task, model_name, smoke):
    model, labels = trainer.model, config["labels"]
    model.config.id2label = dict(enumerate(labels))
    model.config.label2id = {l: i for i, l in enumerate(labels)}
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    preds.to_csv(out / "test_predictions.csv", index=False)
    (out / "split_indices.json").write_text(json.dumps(split))

    headline = {k: round(float(v), 4) for k, v in test_metrics.items() if k != "per_label"}
    info = {"task": task, "base_model": model_name, "trained": time.strftime("%Y-%m-%d"), "seed": SEED,
            "smoke_test": smoke, **config,
            "epochs": trainer.args.num_train_epochs, "validation": validation_record(trainer),
            "split_sizes": {k: len(v) for k, v in split.items()},
            "test_metrics": headline, "test_per_label": test_metrics["per_label"],
            "paper_test_metrics": PAPER[task],
            "source": "code-satp/models/classification-models/train_production.py"}
    (out / "inference_config.json").write_text(json.dumps(info, indent=2))

    print(f"\n=== {task}, {trainer.args.num_train_epochs} epochs: validation {info['validation']}")
    print("Test scores, retrained vs. paper (the paper's are for 2 epochs):")
    for k, v in PAPER[task].items():
        print(f"  {k:12s} {headline.get(k, float('nan')):.4f}   paper {v:.4f}")
    print(f"Saved to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", required=True, choices=["perpetrator", "action-type", "target-type"])
    ap.add_argument("--out", required=True, help="folder for the outputs; a subfolder per task is made")
    # Epochs also set the learning-rate schedule: the Trainer decays the rate linearly to 0 over
    # epochs x steps per epoch, so epoch 2 of a 5-epoch run is not the same model as a 2-epoch run.
    ap.add_argument("--epochs", type=int, default=2,
                    help="training epochs (the paper: 2); also sets the length of the linear learning-rate decay")
    ap.add_argument("--patience", type=int, default=None,
                    help="stop after this many epochs without a better validation score (default: no early stopping)")
    ap.add_argument("--smoke", action="store_true", help=f"quick CPU check with {SMOKE_MODEL} on a few rows")
    a = ap.parse_args()

    out = Path(a.out) / f"{a.task}-{a.epochs}ep"
    out.mkdir(parents=True, exist_ok=True)
    model_name = SMOKE_MODEL if a.smoke else CONFLIBERT
    print(f"{a.task}: {model_name}, {a.epochs} epochs, early stopping: {a.patience or 'no'}; "
          f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    {"perpetrator": train_perpetrator, "action-type": train_action, "target-type": train_target}[a.task](
        out, model_name, a.smoke, a.epochs, a.patience)


if __name__ == "__main__":
    main()
