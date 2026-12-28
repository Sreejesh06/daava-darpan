# Receipts: Patram 1.5 fp16 against Tesseract

The 95 CORD v2 test receipts that have a total (`naver-clova-ix/cord-v2`, test, revision
`7f0115a`, CC BY 4.0), read with the same two bill prompts as the nf4 run in
[`runs/receipts-nf4`](../receipts-nf4), with the weights loaded as fp16 on both T4s (the 16-bit weights do not fit on one).
Made by `notebooks/kaggle_receipt_benchmark.ipynb` with `DATASETS = ["cord"]` and
`QUANT = "fp16"` at commit `da1a80a` (Kaggle, 28 Dec 2026, 48 min).

## Files

- `recordings/patram-fp16.jsonl`: every raw Patram answer with its timing, keyed by image hash
  and prompt.
- `results/cord/`: `metrics.md` is the table, `metrics.json` the same with intervals and the
  `model` block (load time; weights as reported by Transformers; peak memory allocated by
  PyTorch, summed over the GPUs), `receipts.jsonl` the value each method gave for each receipt.

The Tesseract text for these receipts is the same as in the nf4 run. Replay on a CPU:

```
uv run python -m daava_darpan.bench fetch --dataset cord --out bench/cord
uv run python -m daava_darpan.bench run --data bench/cord --quant fp16 \
  --recordings runs/receipts-fp16/recordings/patram-fp16.jsonl \
  --tesseract-text runs/receipts-nf4/recordings/tesseract.jsonl --out results
```
