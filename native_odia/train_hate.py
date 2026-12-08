"""Native Odia training — hate speech (Groups 6 & 7), baseline run.

Fine-tunes a freshly downloaded IndicBERTv2-MLM-only on the native Odia train
file, picks the epoch on a validation split carved from TRAIN only, then
evaluates once on the unchanged native test file.

Deliberately "raw": plain cross-entropy, no class weights, no resampling, no
threshold tuning. This is the reference point later fixes are measured against.

Outside src/ on purpose: CLAUDE.md scopes src/ to Task 1 (dataset construction);
this is the separately assigned native-training component.

Run:  python native_odia/train_hate.py [--run-name baseline] [--epochs 3]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
_REPO = Path(__file__).resolve().parent.parent
for _p in (_REPO, _REPO / "odiaeval-hate-code"):  # project root, or the layout on main
    sys.path.insert(0, str(_p))
from src.textnorm import normalise_for_dedup  # NFC + zero-width stripped + whitespace collapsed
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Native Odia Annotated Data-20261130T084610Z-1-001" / "Native Odia Annotated Data"
FILE = "05_hate_speech_groups_6_7.jsonl"
MODEL = "ai4bharat/IndicBERTv2-MLM-only"
# refs/pr/2: Hugging Face's SFconvertbot safetensors conversion, committed directly
# on top of main @ 8598f13f - the same weights. main ships only pytorch_model.bin,
# which transformers refuses to torch.load on torch < 2.6 (CVE-2025-32434).
REVISION = "7cecbe1d2e6b75cbf75f32deb0bfb232783329b2"
AMP = False  # set from --amp in main()
LABELS = ["neither", "offensive", "hateful"]


def load(split: str) -> list[dict]:
    with open(DATA / split / FILE, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def batches(rows, tok, bs, max_len, shuffle, rng):
    idx = list(range(len(rows)))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        chunk = [rows[j] for j in idx[i : i + bs]]
        enc = tok([r["text"] for r in chunk], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([LABELS.index(r["label"]) for r in chunk])
        yield enc.to(DEVICE)


@torch.no_grad()
def predict(model, rows, tok, bs, max_len):
    model.eval()
    out = []
    for enc in batches(rows, tok, bs, max_len, False, None):
        enc.pop("labels")
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            out.extend(model(**enc).logits.argmax(-1).tolist())
    return out


def metrics(rows, pred) -> dict:
    gold = [LABELS.index(r["label"]) for r in rows]
    rep = classification_report(gold, pred, labels=list(range(len(LABELS))), target_names=LABELS,
                                output_dict=True, zero_division=0)
    return {
        "n": len(rows),
        "accuracy": accuracy_score(gold, pred),
        "macro_f1": f1_score(gold, pred, labels=list(range(len(LABELS))), average="macro", zero_division=0),
        "per_class": {k: rep[k] for k in LABELS},
        "confusion_matrix_rows_gold_cols_pred": confusion_matrix(gold, pred, labels=list(range(len(LABELS)))).tolist(),
        "pred_distribution": dict(Counter(LABELS[p] for p in pred)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="baseline")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--warmup-frac", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--normalise", action="store_true",
                    help="Task 1 normalise_text: NFC, zero-width removed, whitespace collapsed")
    ap.add_argument("--max-grad-norm", type=float, default=None,
                    help="gradient clipping max norm (Task 1 used 1.0)")
    ap.add_argument("--amp", action="store_true",
                    help="mixed precision (fp16 autocast + loss scaling) on the GPU, as in Task 1")
    ap.add_argument("--binary", choices=["offensive_is_hate", "hateful_only"], default=None,
                    help="collapse the 3 native labels to hate / no_hate. offensive_is_hate: "
                         "offensive+hateful -> hate. hateful_only: only hateful -> hate")
    ap.add_argument("--class-weights", action="store_true",
                    help="inverse-frequency class weights in the loss, from the train split")
    args = ap.parse_args()
    global AMP
    AMP = args.amp and DEVICE.type == "cuda"
    sys.stdout.reconfigure(encoding="utf-8")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    out_dir = ROOT / "native_odia" / "results" / args.run_name
    model_dir = ROOT / "native_odia" / "models" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    global LABELS
    train_all, test = load("train"), load("test")
    if args.binary:
        pos = {"hateful"} if args.binary == "hateful_only" else {"offensive", "hateful"}
        LABELS = ["no_hate", "hate"]
        for r in train_all + test:
            r["label"] = "hate" if r["label"] in pos else "no_hate"
    if args.normalise:  # same preprocessing on train, validation and test text
        for r in train_all + test:
            r["text"] = normalise_for_dedup(r["text"])
    # validation comes from TRAIN only, stratified; the test file is not touched until the end
    train, val = train_test_split(train_all, test_size=args.val_frac, random_state=args.seed,
                                  stratify=[r["label"] for r in train_all])
    counts = {name: dict(Counter(r["label"] for r in rs))
              for name, rs in (("train", train), ("validation", val), ("test", test))}
    for k, v in counts.items():
        print(f"{k:<11}{sum(v.values()):>6}  {v}")

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)})

    # inverse-frequency weights, normalised so they average to 1 over the classes
    freq = Counter(r["label"] for r in train)
    weights = torch.tensor([len(train) / (len(LABELS) * freq[l]) for l in LABELS])
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights if args.class_weights else None)
    if args.class_weights:
        print("class weights:", dict(zip(LABELS, [round(w, 3) for w in weights.tolist()])))

    model.to(DEVICE)
    weights = weights.to(DEVICE)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights if args.class_weights else None)
    scaler = torch.cuda.amp.GradScaler(enabled=AMP)
    steps = args.epochs * ((len(train) + args.batch_size - 1) // args.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup_frac * steps), steps)

    history, best, t0 = [], -1.0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for i, enc in enumerate(batches(train, tok, args.batch_size, args.max_len, True, rng)):
            labels = enc.pop("labels")
            with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                logits = model(**enc).logits
            loss = loss_fn(logits.float(), labels)
            scaler.scale(loss).backward()
            if args.max_grad_norm:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad()
            losses.append(loss.item())
            if i % 20 == 0:
                print(f"  epoch {epoch} step {i} loss {np.mean(losses[-20:]):.4f}  "
                      f"{time.time() - t0:.0f}s", flush=True)
        vm = metrics(val, predict(model, val, tok, args.batch_size, args.max_len))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "val_macro_f1": vm["macro_f1"], "val_accuracy": vm["accuracy"]})
        print(f"epoch {epoch}: train loss {np.mean(losses):.4f}  val macro-F1 {vm['macro_f1']:.4f}  "
              f"val acc {vm['accuracy']:.4f}", flush=True)
        if vm["macro_f1"] > best:  # checkpoint selection on VALIDATION only
            best = vm["macro_f1"]
            model.save_pretrained(model_dir)
            tok.save_pretrained(model_dir)

    # single evaluation of the selected checkpoint on the unchanged test file
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(DEVICE)
    best_epoch = max(history, key=lambda h: h["val_macro_f1"])["epoch"]
    val_pred = predict(model, val, tok, args.batch_size, args.max_len)
    test_pred = predict(model, test, tok, args.batch_size, args.max_len)

    result = {
        "run_name": args.run_name,
        "group": "6 & 7",
        "task": ("hate speech detection, binary (" + args.binary + ")" if args.binary
                 else "hate speech detection (3-class: neither / offensive / hateful)"),
        "model": MODEL,
        "model_revision": REVISION,
        "training_data": f"native Odia train/{FILE} only (no benchmark data mixed in)",
        "settings": {k: v for k, v in vars(args).items() if k != "run_name"} | {
            "preprocessing": "normalise_text (NFC, zero-width removed, whitespace collapsed)" if args.normalise else "raw text",
            "gradient_clipping_max_norm": args.max_grad_norm,
            "optimizer": "AdamW", "schedule": "linear with warmup",
            "loss": ("cross-entropy, inverse-frequency class weights" if args.class_weights
                     else "cross-entropy, unweighted"),
            "class_weights": (dict(zip(LABELS, [round(w, 4) for w in weights.tolist()]))
                              if args.class_weights else None),
            "checkpoint_selection": "best validation macro-F1 (validation split from train)",
            "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu",
            "mixed_precision": AMP,
            "torch": torch.__version__,
        },
        "counts": counts,
        "history": history,
        "best_epoch": best_epoch,
        "validation": metrics(val, val_pred),
        "test": metrics(test, test_pred),
        "wall_clock_minutes": round((time.time() - t0) / 60, 1),
    }
    (out_dir / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(out_dir / "test_predictions.jsonl", "w", encoding="utf-8") as fh:
        for r, p in zip(test, test_pred):
            fh.write(json.dumps({"id": r["id"], "text": r["text"], "gold": r["label"],
                                 "pred": LABELS[p]}, ensure_ascii=False) + "\n")

    t = result["test"]
    print(f"\nTEST (best epoch {best_epoch}): accuracy {t['accuracy']:.4f}  macro-F1 {t['macro_f1']:.4f}")
    for k in LABELS:
        c = t["per_class"][k]
        print(f"  {k:<10} P {c['precision']:.3f}  R {c['recall']:.3f}  F1 {c['f1-score']:.3f}  n={int(c['support'])}")
    print("  confusion (rows gold, cols pred):", t["confusion_matrix_rows_gold_cols_pred"])
    print(f"saved {out_dir.relative_to(ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
