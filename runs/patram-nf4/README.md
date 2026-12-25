# Patram 1.5, nf4, two reads

One live run of the full evaluation, kept so anyone can replay it on a CPU and get the same
numbers.

- Model: `bharatgenai/Patram1.5-7B`, 4-bit nf4 weights, vision tower in float16.
- Hardware: Kaggle notebook, one Tesla T4 (16 GB) of two; `notebooks/kaggle_live_run.ipynb`.
- Code: commit `7b39f64` (written into every `metrics.json`).
- Date: 25 December 2026. Run time 74 minutes, model load included.

## Files

- `packs/`: the 60 synthetic packs the model read, 30 rendered and a simulated photo copy of
  each. Recordings are keyed by the hash of each image's bytes, and Pillow versions write
  different bytes, so replay needs these exact images; regenerated packs will not match.
- `recordings/patram-nf4.jsonl`: every raw answer (328 calls), with its seconds and token count.
- `results/nf4`: two reads through the gate. `results/nf4-a` and `nf4-b`: the same recordings
  replayed with one read only.
- `smoke/`: the one-pack check run before the long run, with its recordings and metrics. Its
  pages are byte-identical to `packs/pack_001` and `pack_001_photo`, so they are not repeated.

## Replay

```
uv run python -m daava_darpan.evaluate --packs runs/patram-nf4/packs \
  --recordings runs/patram-nf4/recordings/patram-nf4.jsonl --out results/replay
```

`--reads a` or `--reads b` replays one read. The web app shows these readings with
`uv run python -m daava_darpan.web --samples runs/patram-nf4/packs --recordings
runs/patram-nf4/recordings/patram-nf4.jsonl`.

## What it shows

Of 928 values, 922 were read and accepted correctly (99.4%); none went to review or "could not
read". The other six are all `doctor_signature` on a prescription whose signature line is blank
but carries the printed doctor's name and a "Doctor Signature" caption. Patram answered "yes"
both times, so the gate accepted it and the six planted missing signatures were not flagged.
Every other planted issue was caught (60 of 66 overall), with no false flags on the 20 clean
packs.

The photo copies scored the same as the rendered pages, so this simulation (mild rotation,
tilt, uneven light, blur and JPEG compression) is easier than a real phone photo.
