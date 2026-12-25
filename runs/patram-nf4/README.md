# Patram 1.5, nf4, two reads and a signature question

One live run of the full evaluation, kept so anyone can replay it on a CPU and get the same
numbers.

- Model: `bharatgenai/Patram1.5-7B`, 4-bit nf4 weights, vision tower in float16.
- Hardware: Kaggle notebook, one Tesla T4 (16 GB) of two; `notebooks/kaggle_live_run.ipynb`.
- Date: 25 December 2026, in two sessions on the same pages:
  1. Code `7b39f64`: the two reads of every page (328 calls), 74 minutes with model load.
  2. Code `86ca687`, `FROM_RUN = "runs/patram-nf4"`: the 328 recorded answers were reused and
     only the new signature question went to the model (104 calls), 15 minutes. The two reads'
     prompts did not change between the sessions, so their answers stand as recorded.

## Files

- `packs/`: the 60 synthetic packs the model read, 30 rendered and a simulated photo copy of
  each. Recordings are keyed by the hash of each image's bytes, and Pillow versions write
  different bytes, so replay needs these exact images; regenerated packs will not match.
- `recordings/patram-nf4.jsonl`: every raw answer (432 calls), with its seconds and token count.
  The first 328 lines are the first session's, unchanged.
- `results/nf4`: two reads through the gate plus the signature question. `results/nf4-a` and
  `nf4-b`: the same recordings with one read only.
- `results/before-signature-question/`: the first session's results, with the signature read
  from the two reads' field lists.
- `smoke/`: the one-pack check run before the long run in the second session, with its
  recordings and metrics. Its pages are byte-identical to `packs/pack_001` and `pack_001_photo`.

## Replay

```
uv run python -m daava_darpan.evaluate --packs runs/patram-nf4/packs \
  --recordings runs/patram-nf4/recordings/patram-nf4.jsonl --out results/replay
```

`--reads a` or `--reads b` replays one read. The web app shows these readings with
`uv run python -m daava_darpan.web --samples runs/patram-nf4/packs --recordings
runs/patram-nf4/recordings/patram-nf4.jsonl`.

## What it shows

| | Signature from the field lists | Signature asked on its own |
|---|---|---|
| Values read and accepted correctly | 922 of 928 | 928 of 928 |
| Planted issues caught | 60 of 66 | 66 of 66: 33 distinct issues, each on both copies (95% range 89.6–100%) |
| Missing signatures caught | 0 of 6 | 6 of 6 |
| Flags that were right | 60 of 60 | 66 of 66 |
| Clean packs flagged | 0 of 20 | 0 of 20 |
| Seconds per page | 24.4 (2 calls) | 27.4 (2.63 calls) |

Asked for the signature inside a list of fields, Patram answered "yes" on both reads for a
signature line that was blank but carried the printed doctor's name and a "Doctor Signature"
caption. Asked on its own, pointing at the space above the printed name, it answered "No" on all
six such pages and "Yes" on the 98 signed ones. The question takes 4.8 seconds a call.

Read A alone and read B alone score the same as both reads on this data, so the second read has
not yet shown a gain here; it is kept for pages where the reads disagree, which these clean
synthetic pages do not produce.

The photo copies scored the same as the rendered pages, so this simulation (mild rotation,
tilt, uneven light, blur and JPEG compression) is easier than a real phone photo.
