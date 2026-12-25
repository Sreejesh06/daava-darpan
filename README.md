# Daava-Darpan

A second reader for hospital discharge papers, built on BharatGen's Patram 1.5.

Insurers collect the discharge summary and bill for a claim from the hospital; the family does
not have to submit them. Before leaving on discharge day, the family can photograph the draft
discharge summary, the provisional bill and any prescriptions, and check what the hospital is
about to send. Daava-Darpan reads the photos and flags what can lead an insurer to cut or reject a
claim: history lines that read as a long-standing condition, dates that disagree across pages,
room rent above the policy limit, a bill with no treatment on it, and a missing signature or
stamp on papers that claim checklists require to be signed and stamped. Each flag cites the page
of the family's own policy that makes it matter. A field it cannot read is marked "could not
read" and never guessed.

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
  report.py     one static HTML page per pack: what to ask, whom, and why
  normalize.py  dates and rupee amounts, shared by the reader and the evaluator
  evaluate.py   scores a run against ground truth, with 95% intervals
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

- `REPO_REF` (next to `REPO_URL`) is the branch or tag the notebook clones. Every `metrics.json`
  records the commit it ran (`code_version`, or `unknown` for an attached zip) and the prompt ids
  it used (`prompt_ids`).
- After the main run, one cell replays the same recordings with `--reads a` and `--reads b` into
  `results/<quant>-a` and `results/<quant>-b`: one read against two at no extra GPU cost.

Replay (CPU), from the downloaded bundle:

```
uv run python -m daava_darpan.evaluate --packs packs --recordings recordings/patram-nf4.jsonl --out results
```

Replaying recordings made with other prompt versions stops with an error that names both sets of
prompt ids. Other options: `--reads a|b` (one read), `--policies DIR` (policy YAML directory, every
pack's policy is loaded before the model), `--label TEXT` (heading in `metrics.md`, for example
"held-out wording" or, for a run on ground-truth readings, "rules on ground truth (sanity check)").

### Metrics

Field metrics count the scalar fields in the ground truth:

- `coverage`: share of true fields whose value is accepted (both reads agree).
- `accepted_accuracy`: share of accepted values that are correct.
- `system_accuracy`: share of true fields that are accepted and correct.
- `wrong_among_accepted`: share of accepted values that are wrong.
- `review_share`, `abstain_share`: share of true fields sent to review, or marked "could not read".
- `history_line_recall`, `bill_line_recall`: share of true history lines and bill lines (same
  description and amount) read and accepted.
- `issue_recall`: share of planted issues caught by a flag on the same page (and field, for
  scalar fields); notes that need no action do not count. Also per issue kind.
- `flag_precision`: share of action flags that match a planted issue the same way.
- `false_flag_pack_rate`, `cannot_read_rate`: share of clean packs with any action flag, or with a
  "could not read" flag.
- Speed: seconds per model call, pages per minute, model load time on live runs, and cost per
  1000 pages given a GPU price. Only the calls this run served are counted.

Intervals are 95%: Wilson score intervals for issue recall and the clean-pack rates, and a
bootstrap that resamples whole packs for the rest.

### Family report

```bash
uv run python -m daava_darpan.report --pack data/packs/pack_001 \
  --recordings recordings/patram-nf4.jsonl --out report.html
```

One self-contained page with no scripts, readable on a phone. Flags are grouped by when the family
has to act: ask the hospital before leaving, check before filing, look at the paper yourself, and
for information. Each card shows the reason, the text it came from, the page, and the policy clause.

### Limits

- English and code-mixed pages only.
- All pages are synthetic; accuracy on real hospital paper is not measured.
- The policy's sum insured is assumed unchanged since inception; increases and ported
  sum-insured limits are not modelled. The 60-month moratorium protects only the sum insured
  of the first policy.
- Policy files may set a pre-existing disease wait of up to 48 months, as older schedules can
  carry; newer ones cap it at 36.
- Specified-disease waits (standard exclusion Excl02) and the 30-day initial wait (Excl03) are
  not checked.
- When the admission date cannot be read, cover length is taken as at least the time from first
  inception to the current policy's start date.
- The look-back window that makes an illness pre-existing is not modelled; anything that began
  before cover start counts.
- An illness the rules do not know, listed after a known one ("K/C/O HTN, gout"), is not
  checked against the declared conditions.
- Policy files list declared conditions by short name (htn, diabetes, asthma, hypothyroidism,
  copd, ckd, cad, epilepsy) or a common alias; an unknown name is rejected.
- Flags point at what to ask about; they are not legal or medical advice. They only ask for
  records to be accurate, never for true history to be removed.

Held-out wording, which no rule is tuned on, is generated with
`uv run python -m daava_darpan.synth --out data/packs_heldout --heldout` and reported as a
separate condition.

## Data

Only synthetic documents are used. No real discharge summary, bill, Aadhaar, PAN or bank record
belongs in this repository.
