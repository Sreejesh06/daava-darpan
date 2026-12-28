# Receipts: Patram 1.5 int8 against Tesseract

The 95 CORD v2 test receipts that have a total (`naver-clova-ix/cord-v2`, test, revision
`7f0115a`, CC BY 4.0), read with the same two bill prompts as the nf4 run in
[`runs/receipts-nf4`](../receipts-nf4), with the weights loaded as int8 on one T4 (both visible; the model is placed on the first).
Made by `notebooks/kaggle_receipt_benchmark.ipynb` with `DATASETS = ["cord"]` and
`QUANT = "int8"` at commit `da1a80a` (Kaggle, 28 Dec 2026, 1 h 4 min).

`results/cord/metrics.md` is the table the run printed, copied from the Kaggle log. The
`Model` table gives load time and GPU memory: weights as reported by Transformers, and peak
memory allocated by PyTorch, summed over the GPUs.
