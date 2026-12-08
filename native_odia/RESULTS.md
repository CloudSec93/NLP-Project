# Native Odia training — hate speech (Groups 6 & 7)

Fine-tuning `ai4bharat/IndicBERTv2-MLM-only` on the native Odia train file, evaluated once on
the unchanged native test file. Script: `native_odia/train_hate.py`.

The earlier 3-class runs (neither / offensive / hateful) are kept on the
`multiclass-results` branch, not on `main`.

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
