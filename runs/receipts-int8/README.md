# Receipts: Patram 1.5 int8 against Tesseract

The 95 CORD v2 test receipts that have a total (`naver-clova-ix/cord-v2`, test, revision
`7f0115a`, CC BY 4.0), read with the same two bill prompts as the nf4 run in
[`runs/receipts-nf4`](../receipts-nf4), with the weights loaded as int8 on one T4 (both visible; the model is placed on the first).
Made by `notebooks/kaggle_receipt_benchmark.ipynb` with `DATASETS = ["cord"]` and
`QUANT = "int8"` at commit `da1a80a` (Kaggle, 28 Dec 2026, 1 h 4 min).

## Files

- `recordings/patram-int8.jsonl`: every raw Patram answer with its timing, keyed by image hash
  and prompt.
- `results/cord/`: `metrics.md` is the table, `metrics.json` the same with intervals and the
  `model` block (load time; weights as reported by Transformers; peak memory allocated by
  PyTorch, summed over the GPUs), `receipts.jsonl` the value each method gave for each receipt.

The Tesseract text for these receipts is the same as in the nf4 run. Replay on a CPU:

```
uv run python -m daava_darpan.bench fetch --dataset cord --out bench/cord
uv run python -m daava_darpan.bench run --data bench/cord --quant int8 \
  --recordings runs/receipts-int8/recordings/patram-int8.jsonl \
  --tesseract-text runs/receipts-nf4/recordings/tesseract.jsonl --out results
```

The run first wrote "GPUs used: 2": it counted both T4s on the machine, though int8 weights are
pinned to GPU 0 and the second card held no memory. The count now includes only GPUs that held
memory, and these two files were corrected to 1.
