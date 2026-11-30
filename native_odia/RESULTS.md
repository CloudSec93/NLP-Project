# Native Odia training — hate speech (Groups 6 & 7)

Fine-tuning `ai4bharat/IndicBERTv2-MLM-only` (freshly downloaded) on the native Odia
train file only, then evaluating once on the unchanged native Odia test file.
Three classes: `neither` / `offensive` / `hateful`. Script: `native_odia/train_hate.py`.

## Data

| split | rows | neither | offensive | hateful |
|---|---:|---:|---:|---:|
| train | 1,431 | 1,280 | 109 | 42 |
| validation (10% of train, stratified) | 159 | 142 | 12 | 5 |
| test (unchanged) | 1,034 | 991 | 33 | 10 |

The test file is used once, after checkpoint selection. Checkpoints are selected on
validation macro-F1 only. No benchmark (machine-translated) data is mixed in.

The two minority classes are very small in test: one correct hateful prediction moves
hateful recall by 10 points. Compare runs on the confusion matrix, not macro-F1 alone.

---

## Run 1 — raw baseline

Plain cross-entropy, no class-imbalance handling. This is the reference point.

| setting | value |
|---|---|
| model | `ai4bharat/IndicBERTv2-MLM-only` @ `7cecbe1d` (safetensors of `main@8598f13f`) |
| epochs | 3 |
| learning rate | 2e-5 (AdamW, linear schedule, 10% warmup, weight decay 0.01) |
| batch size | 16 |
| max length | 128 |
| loss | cross-entropy, unweighted |
| seed | 42 |
| device | CPU, 21.6 min |

| | accuracy | macro-F1 | neither F1 | offensive F1 | hateful F1 |
|---|---:|---:|---:|---:|---:|
| **test** | 0.9584 | **0.3263** | 0.979 | 0.000 | 0.000 |
| validation | 0.8931 | 0.3145 | | | |

Test confusion (rows = gold, cols = predicted, order neither / offensive / hateful):

```
[[991, 0, 0],
 [ 33, 0, 0],
 [ 10, 0, 0]]
```

**Reading.** The model predicts `neither` for every test row. Training loss fell each
epoch (0.51 → 0.34 → 0.30) but validation macro-F1 never moved, so the model never
predicted a minority class at all. The 95.8% accuracy is exactly the share of `neither`
in the test file and says nothing about hate detection.

**This can be improved.** The collapse is the textbook result of unweighted
cross-entropy on an 89/8/3 class split with very few minority examples. Planned fixes,
in order: class-weighted loss, longer training at a higher learning rate, minority
oversampling, and repeated seeds to measure stability.

Full numbers: `results/baseline/results.json`. Per-row predictions:
`results/baseline/test_predictions.jsonl`.
