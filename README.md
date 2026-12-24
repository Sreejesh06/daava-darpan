# Daava-Darpan

A second reader for hospital discharge papers, built on BharatGen's Patram 1.5.

On discharge day a family photographs the draft discharge summary, the provisional bill and any
prescriptions. Daava-Darpan reads the photos and flags what health insurers use to cut or reject a
claim: history lines that read as a long-standing condition, dates that disagree across pages, a
missing hospital stamp, room rent above the policy limit, a bill with no treatment on it. Each flag
cites the page of the family's own policy that makes it matter. A field it cannot read is marked
"could not read" and never guessed.

Status: in development. All documents in this repository are synthetic.

## Layout

```
src/daava_darpan/
  schema.py     shared types
  reader/       Patram calls, two-read gate, record and replay of raw outputs
  rules/        deterministic checks that turn readings into flags
  synth/        synthetic claim packs with planted issues and ground truth
  policy.py     policy schedule and clause loader
  policies/     one YAML per policy UIN, shipped with the package
  pipeline.py   pack in, flags out
  normalize.py  dates and rupee amounts, shared by the reader and the evaluator
  evaluate.py   scores a run against ground truth, with bootstrap confidence intervals
  speed.py      latency, pages per minute and cost per 1000 pages from recorded timings
notebooks/      the live GPU run
```

## Development

```
uv sync
uv run pytest -q
uv run ruff check .
```

## Running Patram

Each page is read twice with differently worded prompts. A value is accepted only when both reads
agree; otherwise it is marked for review, or "could not read". Every raw model answer is saved
with its timing, keyed by the page image and the exact prompt text, so a run can be replayed later
without a GPU and gives the same numbers.

Live run (GPU): open `notebooks/kaggle_live_run.ipynb` on Kaggle with two T4 GPUs and a
Hugging Face token in the `HF_TOKEN` secret, from an account that has accepted the model's access
conditions. It generates the packs, checks one pack first, runs the rest and bundles packs,
recordings and results for download. To measure quantisation, list `nf4`, `int8` and `fp16`.

Replay (CPU), from the downloaded bundle:

```
uv run python -m daava_darpan.evaluate --packs packs --recordings recordings/patram-nf4.jsonl --out results
```

## Data

Only synthetic documents are used. No real discharge summary, bill, Aadhaar, PAN or bank record
belongs in this repository.
