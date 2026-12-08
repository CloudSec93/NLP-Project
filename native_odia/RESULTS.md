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

---

## Run 2 — class-weighted loss, longer and stronger training

Changes from run 1: inverse-frequency class weights in the loss
(`neither 0.373`, `offensive 4.376`, `hateful 11.357`), 8 epochs instead of 3, learning
rate 3e-5 instead of 2e-5. Everything else identical (seed 42, same validation split,
checkpoint selected on validation macro-F1). CPU, 50.2 min.

| | accuracy | macro-F1 | neither F1 | offensive F1 | hateful F1 |
|---|---:|---:|---:|---:|---:|
| **test** | 0.8346 | **0.4597** | 0.911 | 0.202 | 0.267 |
| validation (best epoch 2) | | 0.6030 | | | |

| class | precision | recall | support |
|---|---:|---:|---:|
| neither | 0.984 | 0.848 | 991 |
| offensive | 0.120 | 0.636 | 33 |
| hateful | 0.400 | 0.200 | 10 |

Test confusion (rows = gold, cols = predicted, neither / offensive / hateful):

```
[[840, 148, 3],
 [ 12,  21, 0],
 [  2,   6, 2]]
```

Validation macro-F1 by epoch: 0.440, **0.603**, 0.492, 0.490, 0.528, 0.543, 0.528, 0.537.

**Reading.** Test macro-F1 rose from 0.326 to 0.460 and the model now predicts every
class. The cost is precision: 148 `neither` rows are called `offensive`, so accuracy falls
to 83.5% and offensive precision is 12%. Training overfit: loss fell to 0.07 while
validation peaked at epoch 2 and never recovered, so the extra epochs added nothing and
the epoch-2 checkpoint was the one evaluated. With 10 hateful test rows, the 2 correct
hateful predictions are not a stable estimate.

**Next.** Search learning rate and imbalance handling (none / class weights /
oversampling), ideally with 5-fold cross-validation on the train file, since the
17-row minority validation split is too small to pick a winner reliably.

Full numbers: `results/weighted_8ep_lr3e-5/results.json`.

---

## Task 3 — same training settings as Task 1 (branch `task3-same-settings`)

Instruction: retain the Task 1 preprocessing, learning rate, batch size, epochs, maximum
sequence length, seed, optimizer and checkpoint-selection metric; only the training data
changes to the Native Odia file, with validation carved from the native train pool only and
the native test set unchanged.

The Task 1 student-training settings are not recorded in this repository (it only built the
dataset), so the first native run's settings (`1f6c003`) are used as the stand-in for them:
AdamW (weight decay 0.01), lr 2e-5, linear schedule with 10% warmup, batch size 16,
3 epochs, max length 128, seed 42, unweighted cross-entropy, best validation macro-F1.
**To be confirmed against the actual Task 1 settings.**

| | accuracy | macro-F1 | neither F1 | offensive F1 | hateful F1 |
|---|---:|---:|---:|---:|---:|
| **test** | 0.9584 | **0.3263** | 0.979 | 0.000 | 0.000 |
| validation | 0.8931 | 0.3145 | | | |

Test confusion: `[[991,0,0],[33,0,0],[10,0,0]]`. Validation macro-F1 was 0.3145 in all
three epochs; epoch 1 was selected. CPU, 25.2 min.

Identical to the first baseline run (same test macro-F1 to the last digit), so the run
reproduces deterministically on CPU. The model predicts `neither` for every row.

Full numbers: `results/task3_same_settings/results.json`.

---

## Task 3 — matched to the actual Task 1 settings (branch `task3-task1-settings`)

The Task 1 configuration was supplied (`task1/config.yaml` and its training logs). The
earlier Task 3 run differed from it in batch size, max sequence length, preprocessing and
gradient clipping. This run matches all of them; only the training data is the native file.

| setting | Task 1 | this run |
|---|---|---|
| learning rate | 2e-5 | 2e-5 |
| epochs | 3 | 3 |
| seed | 42 | 42 |
| optimiser | AdamW, weight decay 0.01 | same |
| schedule | linear, 10% warmup | same |
| checkpoint choice | best validation macro-F1 | same |
| batch size | 32 | **32** |
| max sequence length | 256 | **256** |
| preprocessing | `normalise_text` (NFC, zero-width removed, whitespace collapsed) | **same, on train/val/test text** |
| gradient clipping | max norm 1.0 | **1.0** |
| precision | mixed precision, GPU | **mixed precision, GTX 1650** |

Loss is plain unweighted cross-entropy, as in Task 1. Validation is a stratified 10% of the
native train file; the native test file is unchanged.

| | accuracy | macro-F1 | neither F1 | offensive F1 | hateful F1 |
|---|---:|---:|---:|---:|---:|
| **test** | 0.9584 | **0.3263** | 0.979 | 0.000 | 0.000 |
| validation | 0.8931 | 0.3145 | | | |

Test confusion: `[[991,0,0],[33,0,0],[10,0,0]]`. Validation macro-F1 was 0.3145 in all
three epochs; epoch 1 selected. 13.6 min on the GPU.

**Reading.** Matching the Task 1 settings does not change the outcome: the model still
predicts `neither` for every test row and the scores are identical to the earlier runs
with different batch size, length, preprocessing and clipping. The collapse comes from the
class imbalance in the native data (89/8/3), not from those settings. Run 2 (class
weights) is the only change so far that moved the result, and it is not a Task 1-matched
setting.

Full numbers: `results/task3_task1_matched/results.json`.

---

## Task 3 — binary, Task 1 settings (branch `task3-binary`)

Task 1 was a binary HATE / NON_HATE classifier, so the native labels are collapsed to match:
**hateful -> HATE; offensive and neither -> NON_HATE** (`--binary hateful_only`).
All training settings are the Task 1 ones (batch 32, max length 256, `normalise_text`,
gradient clipping 1.0, mixed precision, lr 2e-5, 3 epochs, seed 42, AdamW wd 0.01, linear
schedule 10% warmup, unweighted cross-entropy, best validation macro-F1). Validation is a
stratified 10% of the native train file; the native test file is unchanged.

| split | rows | NON_HATE | HATE |
|---|---:|---:|---:|
| train | 1,431 | 1,389 | 42 |
| validation | 159 | 154 | 5 |
| test | 1,034 | 1,024 | 10 |

| | accuracy | macro-F1 | NON_HATE F1 | HATE P | HATE R | HATE F1 |
|---|---:|---:|---:|---:|---:|---:|
| **test** | 0.9903 | **0.4976** | 0.995 | 0.000 | 0.000 | 0.000 |
| validation | 0.9686 | 0.4920 | | | | |

Test confusion (rows gold, cols pred; NON_HATE / HATE): `[[1024,0],[10,0]]`. Validation
macro-F1 was 0.4920 in all three epochs; epoch 1 selected. 12.9 min on the GPU.

**Reading.** The model predicts NON_HATE for every test row, so it finds none of the 10 HATE
rows. Accuracy 99.0% is exactly the NON_HATE share of the test file. Macro-F1 is ~0.50
because the NON_HATE class scores ~1.0 and the HATE class 0. With 42 HATE training rows
(2.9%) and an unweighted loss the model never learns the minority class.

Full numbers: `results/task3_binary_hateful_only/results.json`.
