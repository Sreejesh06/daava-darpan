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
  pipeline.py   pack in, flags out
data/policies/  one YAML per policy UIN
```

## Development

```
uv sync
uv run pytest -q
uv run ruff check .
```

## Data

Only synthetic documents are used. No real discharge summary, bill, Aadhaar, PAN or bank record
belongs in this repository.
