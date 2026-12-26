# Receipts: Patram 1.5 nf4 against Tesseract

Public receipt test sets read on a Kaggle T4 with the same two bill prompts the claim checker
sends, and with Tesseract OCR plus simple rules as the baseline. Made by
`notebooks/kaggle_receipt_benchmark.ipynb` at commit `16afc70` (Kaggle, 25 Dec 2026, 3 h 8 min).

| Set | Revision | Receipts | Fields scored | Licence |
| --- | --- | --- | --- | --- |
| SROIE (`podbilabs/sroie-donut`, test) | `2bf705b` | 347 | date, total | ICDAR 2019 competition data; no licence stated; used for evaluation only |
| CORD v2 (`naver-clova-ix/cord-v2`, test) | `7f0115a` | 100 (95 with a total) | total | CC BY 4.0 |

The images are not stored here; `python -m daava_darpan.bench fetch` downloads them at the
pinned revisions. Nothing was trained or tuned on these sets.

## Files

- `recordings/patram-nf4.jsonl`: every raw Patram answer with its timing, keyed by image hash
  and prompt.
- `recordings/tesseract.jsonl`: every Tesseract text with its timing. People's names, such as
  those after "Cashier" or "Salesperson", are replaced with `X`, and email addresses with
  `[email]`; digits are kept, and every date and total the baseline reads is unchanged.
- `results/receipts/`: both sets together; `results/sroie/`, `results/cord/`: each set alone.
  `metrics.md` is the table, `metrics.json` the same with intervals, `receipts.jsonl` the value
  each method gave for each receipt.

Replay on a CPU, with the images fetched:

```
uv run python -m daava_darpan.bench fetch --dataset sroie --out bench/sroie
uv run python -m daava_darpan.bench fetch --dataset cord --out bench/cord
uv run python -m daava_darpan.bench run --data bench/sroie --data bench/cord \
  --recordings runs/receipts-nf4/recordings/patram-nf4.jsonl \
  --tesseract-text runs/receipts-nf4/recordings/tesseract.jsonl --out results
```

## Checked after download

Every one of the 447 per-receipt rows was rebuilt from the raw recorded answers with the code at
`16afc70` and matched the row Kaggle wrote, and scoring the rebuilt rows gave the same
`metrics.json`. Three SROIE test receipts are byte-identical copies of earlier ones (`0012` of
`0009`, `0076` of `0074`, `0344` of `0035`), so 447 receipts hold 444 distinct images; each copy
is scored with its own label.

## Results (both sets)

| Total | Read right | Value given | Wrong among given |
| --- | --- | --- | --- |
| Patram, two reads | 424 of 442 (95.9%) | 431 | 7 (1.6%) |
| Patram, read A alone | 427 of 442 (96.6%) | 441 | 14 (3.2%) |
| Patram, read B alone | 430 of 442 (97.3%) | 442 | 12 (2.7%) |
| Tesseract + rules | 126 of 442 (28.5%) | 255 | 129 (50.6%) |

| Date (SROIE) | Read right | Value given | Wrong among given |
| --- | --- | --- | --- |
| Patram, two reads | 331 of 347 (95.4%) | 336 | 5 (1.5%) |
| Patram, read A alone | 335 of 347 (96.5%) | 342 | 7 (2.0%) |
| Patram, read B alone | 333 of 347 (96.0%) | 340 | 7 (2.1%) |
| Tesseract + rules | 240 of 347 (69.2%) | 263 | 23 (8.7%) |

Seconds per receipt: Patram two reads 23.6, Tesseract 1.1. 95% intervals are in each
`metrics.md`.

## What it shows

- Patram reads the total right on 96% of receipts, Tesseract with keyword rules on 29%. The
  baseline is simple: it takes the largest amount on a line that says total, amount due or
  similar. A stronger OCR pipeline would close some of the gap.
- The second read trades coverage for safety. Accepting a value only when both reads agree
  halves the wrong totals that get through (14 to 7) and sends 10 more receipts to a person.
- The gate cannot catch a mistake both reads make. Of the 12 wrong values it accepted, 8 are
  digits misread the same way twice on faded thermal paper (18.10 for 19.10, 2016 for 2018,
  28/04 for 26/04); two are another amount or date printed on the receipt (7.65 for 7.20,
  21/07/88 for 05/06/2018); two,
  169.78 for 169.80 and 62,000 for 61,799, may be the receipt's rounded payable amount rather
  than a misread.

## Why receipts are only part of the evidence

There is no public benchmark of Indian discharge summaries or hospital bills, and real medical
records cannot be used. Receipts test the two bill fields the checker relies on, a date and a
total, on real printed paper photographed by real people; they do not test history lines,
stamps, signatures or Indian hospital layouts.
