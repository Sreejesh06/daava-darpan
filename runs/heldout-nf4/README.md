# Patram 1.5, nf4, on documents the checker was not built on

One live run on three sets that no rule or prompt was written against:

- `real-format`: ten fictional stays typed onto a discharge card that a TPA publishes for
  hospitals, each with a bill in a different layout from the synthetic packs.
- `sample-summary`: the filled example in a discharge summary format that a hospital software
  company publishes (pages 4 to 6 of its PDF): a fictional patient, three pages, no stamp, and
  "(signed)" typed where the doctor would sign.
- `smartdoc`: 470 phone photos of 10 French shop receipts from SmartDoc-QA (CC BY 4.0), taken
  with two phones under five lights, sharp and at several blur levels, with the original scans.

Run details:
- Model: `bharatgenai/Patram1.5-7B`, 4-bit nf4 weights, vision tower in float16.
- Hardware: Kaggle notebook, one Tesla T4; `notebooks/kaggle_heldout_run.ipynb`.
- Code: `9729131`, 26 December 2026, 7 hours 15 minutes including downloads and Tesseract.
- Re-scored with code `e7f78b9`, from the same recorded answers; no new model calls.

## Files

- `packs/`: each pack's `pack.json` and answer key (`truth.json`), and `sources.json` with the
  two PDFs' URLs and SHA-256 hashes. The page images are not here: both PDFs belong to their
  publishers. `python -m daava_darpan.published --out DIR` downloads them, checks the hashes and
  renders the same packs.
- `smartdoc/labels.jsonl`: the date and total of each receipt, checked by hand against the
  original scans, and each photo's phone, light and blur. `python -m daava_darpan.bench fetch
  --dataset smartdoc` pulls the same 470 photos from the archive, about 1.5 GB of range requests
  out of 13.7 GB.
- `recordings/patram-nf4.jsonl`: every raw answer for the TPA-card forms and the receipts (992
  calls), with seconds and token counts. The nine answers for the published sample summary are
  left out, because they copy that company's page text.
- `recordings/tesseract.jsonl`: Tesseract's text for each receipt photo.
- `results/as-run/`: the metrics the notebook wrote, with code `9729131`.
- `results/rescored/`: the same answers scored with code `e7f78b9`, which keeps history that a
  read returns as one string, counts a history line read together with its printed form label,
  and checks a multi-page summary's signature once, on its last page.

## Replay

The receipts replay exactly, because each photo is the archive's own bytes:

```
uv run python -m daava_darpan.bench fetch --dataset smartdoc --out bench/smartdoc
uv run python -m daava_darpan.bench run --data bench/smartdoc \
  --recordings runs/heldout-nf4/recordings/patram-nf4.jsonl \
  --tesseract-text runs/heldout-nf4/recordings/tesseract.jsonl --out results/smartdoc
```

The two PDF sets do not replay from these recordings on every machine. Recordings are keyed
by the bytes of each page image, and the PNGs written on Kaggle differ in bytes from those
written on a Mac with the same pages. To check the numbers, the packs were rebuilt on a Mac
(every `pack.json` and `truth.json` matched byte for byte), each recorded answer was paired
with its page in run order, every pairing was confirmed by the patient name and dates read,
and the pages were scored again: the result matched the notebook's metrics exactly. Each
receipt's reads were also parsed again from the raw answers, and the scores matched.

## Results

TPA-card forms, scored with `e7f78b9`:

| | Result |
| --- | --- |
| Values accepted, and right | 138 of 140 accepted, 137 right; 2 sent to review |
| History lines found | 10 of 10 (1 of 10 with `9729131`, which needed an exact match) |
| Bill lines found | 45 of 45 |
| Planted issues flagged | 7 of 7 |
| Flags that match a planted issue | 7 of 8 |
| Clean stays with an action flag | 1 of 3 |

The one wrong value is a duration of symptoms. The one extra flag is a missing stamp on the
first page of a two-page bill, stamped only on its last page: the model read the page right,
and the stamp check asks for a stamp on every bill page.

Published sample summary, scored with `e7f78b9`: the name, dates, duration and all three
signature answers were right. One of three stamp answers was wrong (a stamp seen on page 1,
which has none), so 4 of 5 issues were flagged and all 4 flags matched an issue. With
`9729131`, 3 of 5 and 3 of 5.

Receipt photos, two reads, as run:

| Photos | Date: right / wrong / none | Total: right / wrong / none |
| --- | --- | --- |
| Original scans, 10 | 10 / 0 / 0 | 10 / 0 / 0 |
| Sharp photos, 160 | 116 / 13 / 31 | 117 / 16 / 27 |
| Blurred photos, 300 | 68 / 44 / 188 | 74 / 70 / 156 |
| All 470 | 194 / 57 / 219 | 201 / 86 / 183 |

Tesseract with the keyword rules read 14 dates and 5 totals right of 470. Its rules look for
English words such as "total" and do not know "TOTAL A PAYER" or "PRIX TTC"; they were not
changed for this set. Read B alone gets more values right than both reads together (249 dates,
267 totals) and more wrong (158 dates, 177 totals). Seconds per receipt: 50.0 for both reads,
1.3 for Tesseract.

## Credit

SmartDoc-QA: Nibal Nayef, Muhammad Muzzamil Luqman, Sophea Prum, Sebastien Eskenazi, Joseph
Chazalon and Jean-Marc Ogier, "SmartDoc-QA: A dataset for quality assessment of smartphone
captured document images - single and multiple distortions", IAPR TC11, version 1.0, 23 August
2015, [zenodo.org/records/5293201](https://zenodo.org/records/5293201), CC BY 4.0.
