# Daava-Darpan

A second reader for hospital discharge papers, built on BharatGen's Patram 1.5.

Insurers collect the discharge summary and bill for a claim from the hospital; the family does
not have to submit them. Before leaving on discharge day, the family can photograph the draft
discharge summary, the provisional bill and any prescriptions, and check what the hospital is
about to send. Daava-Darpan reads the photos and flags what can lead an insurer to cut or reject a
claim: history lines that read as a long-standing condition, dates that disagree across pages,
room rent above the policy limit, a bill with no treatment on it, an illness admission in the
first 30 days of cover, a same-day discharge, and a missing signature or stamp on papers that
claim checklists require to be signed and stamped. History, room-rent, tests-only and 30-day
flags cite the policy clause or standard exclusion that makes them matter. A field it cannot
read is marked "could not read", not filled in, and a photo with nothing readable on it is sent
back for a retake.

**Try it:** [live demo on Hugging Face](https://huggingface.co/spaces/Sreejesh06/daava-darpan)
· [3-minute video](https://youtu.be/-hceJIgIKhE). The demo replays recorded reads of 30 synthetic
families; to read your own pages, use `notebooks/check_your_papers.ipynb` on a free Kaggle T4.

**Replaying the numbers.** The synthetic-pack results replay on a CPU in seconds
([Running Patram](#running-patram)). Receipt and photo results replay after downloading the public
sets ([`runs/receipts-nf4`](runs/receipts-nf4), [`runs/heldout-nf4`](runs/heldout-nf4)). The two
published-form sets were re-scored from recorded answers; their images do not render byte for byte
the same on every machine, so they do not replay from the recordings everywhere.

## At a glance

| | Patram 1.5, 4-bit, one T4 GPU |
| --- | --- |
| Receipt totals read right, 442 real scanned receipts (SROIE, CORD) | 95.9%, against 28.5% for Tesseract OCR with rules |
| Totals read right, 160 sharp real phone photos (SmartDoc-QA) | 73% (117 of 160), against 0 of 160 for Tesseract |
| A TPA's published discharge card, filled with our 10 fictional stays | 7 of 7 issues found, 1 false flag in 3 clean stays; 137 of 138 accepted values right |
| A hospital software firm's published sample summary | 4 of 5 issues found, no false flags; 3 of 3 signature answers right |
| 30 synthetic claim packs, each also as a photo copy | 33 of 33 planted issues on both copies; 0 of 10 clean packs flagged |
| Speed and cost | 27.4 s a page, $4.00 per 1,000 pages, about ₹2 a hospital stay |
| Quantisation, 95 CORD receipts | 4-bit 93.7%, 8-bit 94.7%, 16-bit 96.8% of totals right, no detectable difference (McNemar p = 0.25); 4-bit is fastest and cheapest |

2,712 Patram 1.5 answers are recorded in [`runs/`](runs), 2,280 of them on public benchmarks and
published forms, over 12.5 hours of generation on Kaggle T4s.

**What is different.** Most claim tools in India serve insurers, or help a family after a
rejection. Daava-Darpan checks the hospital's papers on the family's side, before discharge,
while the billing desk can still correct them. Patram 1.5 reads every page twice with two
prompts and a value is kept only when both reads agree; the flags come from fixed rules, so each
one cites the policy clause behind it.

The demo's sample families are synthetic. The model is also measured on public receipt scans
and phone photos and on two published hospital forms, which the tests download at run time; the
repository keeps their answer keys and results, not the documents.

## Results

Patram 1.5 (4-bit nf4) read 60 synthetic packs on a Kaggle T4: 30 rendered, each with a
simulated photo copy. The run, its raw answers and the exact page images are in
[`runs/patram-nf4`](runs/patram-nf4), and replay on a CPU gives the same numbers.

| | Patram 1.5, two reads and a signature question | 95% interval, distinct documents |
| --- | --- | --- |
| Values read and accepted correctly | 464 of 464, on both copies (928 of 928) | 99.2% to 100% |
| Sent to review or "could not read" | 0 | |
| Bill lines and history lines found, both copies | 328 of 328, 148 of 148 | |
| Planted issues flagged | 33 of 33, on both copies (66 of 66) | 89.6% to 100% |
| Action flags that match a planted issue | 66 of 66 | |
| Clean families with any action flag | 0 of 10, on both copies (0 of 20) | 0% to 27.8% |
| Time per page | 27.4 s | |

Each pack's simulated photo copy is the same document as its render, so the intervals (Wilson)
count the 30 distinct documents, not 60. `metrics.md` also gives a bootstrap over whole packs,
which cannot leave 100% when every pack scores 100%.

The first version asked for the signature inside each read's list of fields. It missed all six
blank signature lines that carry a printed doctor's name and a "Doctor Signature" caption:
Patram answered "yes" on both reads, and two reads catch disagreement, not a mistake made the
same way twice (60 of 66 issues, 922 of 928 values). The signature is now a question of its own,
pointing at the space above the printed name; it got all 104 signature pages right, adding about
5 seconds to a page that has one. That question was written after seeing the miss on these same
pages, so 104 of 104 is not a held-out result. Read A or read B alone scores the same as both on these pages.
The photo copies scored the same as the rendered pages, so the simulated photos are easier than
real ones. With each pack's answer key in place of the model, the rules catch 33 of 33 planted
issues (39 of 39 on held-out wording).

### Public benchmark: receipts

There is no public test set of Indian discharge papers, and real medical records cannot be used,
so the two bill fields the checker relies on, the date and the total, were measured on public
receipt test sets: SROIE (347 receipts) and CORD v2 (100). Same bill prompts as the checker,
same Kaggle T4, against Tesseract OCR with simple keyword rules. Run, raw answers and per-receipt
results: [`runs/receipts-nf4`](runs/receipts-nf4).

| Total, 442 receipts | Read right | Wrong among values given |
| --- | --- | --- |
| Patram, two reads | 95.9% (93.7% to 97.4%) | 7 of 431 (1.6%) |
| Patram, one read (A) | 96.6% | 14 of 441 (3.2%) |
| Patram, one read (B) | 97.3% | 12 of 442 (2.7%) |
| Tesseract + rules | 28.5% | 129 of 255 (50.6%) |

Dates on SROIE: 95.4% read right with two reads, 69.2% with Tesseract. Requiring both reads to
agree cuts the wrong totals that get through from 14 (read A) or 12 (read B) to 7, and sends 11
receipts to a person. Read B alone gets more totals right (97.3%); the gate trades 6 right answers
for 5 fewer wrong ones, because a wrong total that reaches the insurer costs more than a second
look; it cannot
catch a digit both reads misread the same way, which is what 8 of its 12 accepted mistakes
are. Seconds per receipt: 23.6 for Patram, 1.1 for Tesseract.

### Agreement as a confidence signal

The gate treats agreement between the two prompts as evidence that a value is right, in the
spirit of selective prediction (answer only when confident) and self-consistency (trust answers
that independent attempts share). On public documents that holds:

| Set | Total right when both reads agree | When they disagree, read A right | read B right |
| --- | --- | --- | --- |
| 442 scanned receipts (SROIE, CORD) | 424 of 431 (98.4%) | 3 of 10 | 5 of 10 |
| 160 sharp phone photos (SmartDoc-QA) | 117 of 133 (88.0%) | 1 of 18 | 14 of 18 |

Disagreement marks values to check, not values that are always wrong: on photos read B is usually
the right one. Neither read can tell which, so those values go to a person. Recompute from the
recorded results:

```
uv run python -m daava_darpan.bench agreement runs/receipts-nf4/results/receipts/receipts.jsonl
uv run python -m daava_darpan.bench agreement \
  runs/heldout-nf4/results/as-run/smartdoc/receipts.jsonl --blur none
```

### Held-out documents

Three sets that no rule or prompt was written against, read on a Kaggle T4. Run, raw answers
and the checks behind these numbers: [`runs/heldout-nf4`](runs/heldout-nf4).

| Set | Values | Issues flagged | Flags that match an issue |
| --- | --- | --- | --- |
| 10 stays typed onto a TPA's published discharge card, new bill layouts | 137 right of 138 accepted, 2 to review; history lines 10 of 10 | 7 of 7 | 7 of 8 |
| A hospital software company's published sample summary, 3 pages | 9 of 10 right | 4 of 5 | 4 of 4 |

The TPA-card stays include three with nothing to ask; one drew a flag, a missing stamp on the
first page of a two-page bill that is stamped only on its last page. On the sample summary the
model saw a stamp on a page that has none, which hid one of the three missing-stamp issues.

These numbers use two fixes made after this run, scored again from the same recorded answers:
a read that returns the history as one string instead of a list is now kept, and a history
line read together with its printed form label now counts. Before them, the same answers gave 1
of 10 history lines on the TPA card and 3 of 5 issues on the sample. A multi-page summary's
signature is now checked once, on its last page, which removed two extra flags on the sample.

Real phone photos: 460 photos plus the 10 original scans of 10 French shop receipts from SmartDoc-QA, taken with two
phones under five lights, sharp and at several blur levels.

| Receipt photos, two reads | Date: right / wrong / none | Total: right / wrong / none |
| --- | --- | --- |
| Original scans, 10 | 10 / 0 / 0 | 10 / 0 / 0 |
| Sharp photos, 160 | 116 / 13 / 31 | 117 / 16 / 27 |
| Blurred photos, 300 | 68 / 44 / 188 | 74 / 70 / 156 |

On sharp photos Patram reads 72.5% of dates and 73% of totals right; of the values it gives, 10% of
dates and 12% of totals are wrong. Blur takes most values away and makes the rest unreliable: of totals given on
blurred photos, nearly half are wrong. So a blurred photo should be retaken, not read. Tesseract
with the keyword rules read 14 dates and 5 totals right of 470, all 5 totals on the original
scans and none of 160 on sharp photos; its rules look for English words and were not changed for
French receipts, so it is a weak baseline here.

**Retake before reading the rest.** When nothing on a photo passes the two-read check, the report
asks for that photo again instead of listing its gaps. On these recorded reads that asks for a
retake on 148 of 300 blurred photos, 10 of 160 sharp ones and none of the 10 scans
(`python -m daava_darpan.quality --results runs/heldout-nf4/results/as-run/smartdoc/receipts.jsonl`).
It does not catch the 70 blurred photos where both reads agreed on a wrong total; that needs a
better read, not a retake prompt. An image-only sharpness score (variance of the Laplacian) did
not separate blurred from sharp photos here, because the receipt fills only part of the frame and
lighting moves the score more than blur, so it is not used.

**See the real documents.** The web app's [Real documents](https://huggingface.co/spaces/Sreejesh06/daava-darpan/real)
page shows public receipts and SmartDoc phone photos with both reads, what was kept and the true
total, including a shared mistake and a retake. Rebuild it with
`python -m daava_darpan.web.real --cord bench/cord --smartdoc bench/smartdoc`.

### Cost

At $0.526 an hour for one T4 (AWS g4dn.xlarge on demand, as listed on instances.vantage.sh on
25 Dec 2026), 27.4 s a claim page is about $4.00 per 1,000 pages, roughly two rupees for a
five-page hospital stay. Kaggle's free T4 quota covers about 3,900 pages a week.

### Quantisation

The same 95 CORD receipts, the same two prompts, loaded three ways on Kaggle T4s:

| Weights | Totals right, two reads | Right when a total is given | Seconds per receipt | Weights in GPU memory | Peak GPU memory | GPUs | Cost per 1,000 receipts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nf4, 4-bit | 89 of 95 (93.7%; 86.9–97.1%) | 89 of 91 (97.8%) | 20.85 | not recorded | not recorded | 1 | $3.05 |
| int8, 8-bit | 90 of 95 (94.7%; 88.3–97.7%) | 90 of 93 (96.8%) | 33.73 | 8.42 GiB | 10.51 GiB | 1 | $4.93 |
| fp16, 16-bit | 92 of 95 (96.8%; 91.1–98.9%) | 92 of 93 (98.9%) | 24.70 | 14.46 GiB | 16.91 GiB | 2 | $7.22 |

Paired on the same receipts, fp16 gets 3 totals right that nf4 misses and nf4 none that fp16
misses (exact McNemar p = 0.25): no detectable difference on 95 receipts. Read B gives the same
total on every receipt under all three; the differences come from read A. nf4 gives 91 totals with
2 wrong, fp16 93 with 1 wrong, and the gate sends the rest to a person. One int8 call ran to the
1,024-token cap (116.5 s); without it int8 averages 32.7 s. fp16 here is float16, not the model
card's bfloat16, which the T4 lacks; the vision tower and output layer stay in float16 in every row. fp16 does not
fit on one 16 GB T4 and needs both; int8 fits on one but was the slowest of the three. nf4 is the cheapest and fits one card, so the checker uses it.
Cost is seconds per receipt at $0.526 per T4-hour, times two for fp16. The nf4 run predates the
memory columns. Results: [`runs/receipts-int8`](runs/receipts-int8),
[`runs/receipts-fp16`](runs/receipts-fp16); the nf4 row is
[`runs/receipts-nf4/results/cord`](runs/receipts-nf4/results/cord/metrics.md).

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
  check.py      photos of one hospital stay in, family report out
  web/          web app: landing, sample families, photo check and report (standard library)
  normalize.py  dates and rupee amounts, shared by the reader and the evaluator
  evaluate.py   scores a run against ground truth, with 95% intervals
  speed.py      latency, pages per minute and cost per 1000 pages from recorded timings
notebooks/      the live GPU run
runs/           recorded live runs: page images, raw answers and metrics, replayable on a CPU
```

## Development

```
uv sync
uv run pytest -q
uv run ruff check .
```

## Web app

```
uv run python -m daava_darpan.web            # http://127.0.0.1:8765
```

The home page explains the check for a family at the discharge counter, and `/check` opens it on
any of the 30 sample families. They are synthetic packs generated on first start with the same
seed and count as the GPU run (`--n 30 --seed 7`). With no recordings, their pages are read from
each pack's answer key, and every report says so. Add `--samples runs/patram-nf4/packs
--recordings runs/patram-nf4/recordings/patram-nf4.jsonl` to replay the recorded Patram reads
through the two-read gate instead; the "How each value was read"
tab then shows both raw reads and the gate's mark for every value. Reading a visitor's own photos
needs `--live --recordings FILE.jsonl` on a GPU machine. Without it the app says so and reads
nothing.

The pages need no build step and no new dependency. Fonts load from Google Fonts; the one-page
report from `check.py` and `/api/report` uses system fonts and loads nothing.

## Running Patram

Each page is read twice with differently worded prompts. A value is accepted only when both reads
agree; otherwise it is marked for review, or "could not read". Pages with a doctor's signature
get a third, short question about the signature alone, whose plain yes or no decides that field
(anything else goes to review). Every raw model answer is saved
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
"held-out wording"). `--oracle` runs the rules on each pack's answer key instead of model reads:
the ceiling a perfect reader could reach, to compare with one read (`--reads a`) and two reads.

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

`per_field` in `metrics.json` (and a table in `metrics.md`) gives `coverage`, `accepted_accuracy`
and `system_accuracy` for each scalar field. One read and two reads are not comparable on
`coverage`; compare them on `wrong_among_accepted` and `issue_recall`.

Intervals are 95%: Wilson score intervals for issue recall and the clean-pack rates, and a
bootstrap that resamples whole packs for the rest.

### Family report

```bash
uv run python -m daava_darpan.report --pack runs/patram-nf4/packs/pack_001 \
  --recordings runs/patram-nf4/recordings/patram-nf4.jsonl --out report.html
```

One self-contained page with no scripts, readable on a phone. Flags are grouped by when the family
has to act: ask the hospital before leaving, check before filing, look at the paper yourself, and
for information. Each card shows the reason, the text it came from, the page, and the policy clause.

### Check your own papers

**Use synthetic or public papers only.** Do not upload a real patient's discharge papers, bills,
Aadhaar, PAN or bank details to a shared notebook.

The quickest way: open `notebooks/check_your_papers.ipynb` on Kaggle or Colab with a free T4 GPU
and a Hugging Face token (see its first cell). Add photos of one hospital stay, type your policy
schedule, and Run all; the report appears in the notebook. With no photos it checks a synthetic
sample family, so you can see a report first.

`check` is the command behind it. It reads photos of one hospital stay and writes the family
report, with no pack.json needed.

```bash
# Read with Patram on a GPU and save what it read (pip install ".[live]")
python -m daava_darpan.check --live --quant nf4 \
  --photos summary.jpg bill.jpg prescription.jpg \
  --policy SAMPLE-HEALTH-001 --recordings recordings/family.jsonl --out report.html

# Replay the same photos later, no GPU: drop --live and --quant
```

- `--photos`: page images, in order; they become p1, p2 ... and the report says "Bill, page 2".
- `--kinds`: one per photo: `discharge_summary` (or `summary`), `bill`, `prescription`. Leave it
  out and Patram is asked which paper each photo is (one short question per photo, recorded like
  every other answer); photos that are none of the three are named in the report and not checked.
- `--policy`: a shipped policy id or the path to a policy YAML. The YAML may hold only the
  schedule (`insurer`, `start_date`, `ped_waiting_months`, and optionally
  `room_rent_limit_per_day`, `first_inception_date`, `declared_conditions`); flags then cite the
  standard clauses (Excl01, Excl04, the moratorium, room rent) without a page number.
- `--recordings`: with `--live`, raw outputs are added here; without it, pages are replayed from
  it. Recordings match photos by their exact bytes, so a re-saved photo must be read again.

### Scope

- English pages only. The model card also lists pages that mix English with another language;
  none were tested here.
- Published hospital forms: a TPA's discharge card filled with ten fictional stays, and a
  published sample summary with a fictional patient; both are read as rendered pages.
- The signature is judged by one question, not two reads; it was right on 104 of 104 synthetic
  pages, but a single read has no second read to disagree with.
- Simulated photos are milder than real phone photos. On real phone photos of receipts, blur
  makes values unreliable. A page with nothing that passes both reads is sent back for a
  retake, but a blurred photo where both reads agree on a wrong value is not caught (70 of 300
  blurred receipt photos).
- The stamp check asks for a stamp on every summary and bill page; a bill stamped only on its
  last page draws a flag on its other pages.
- The policy's sum insured is assumed unchanged since inception; increases and ported
  sum-insured limits are not modelled. The 60-month moratorium protects only the sum insured
  of the first policy.
- Policy files may set a pre-existing disease wait of up to 48 months, as older schedules can
  carry; newer ones cap it at 36.
- Specified-disease waits (standard exclusion Excl02) are not checked. The 30-day initial wait
  (Excl03) is checked from the admission date and the cover start; an accident is recognised
  only from words in the diagnosis.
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
separate condition. `--clean-share` sets the share of packs with no planted issue (default 1/3);
more clean packs tighten the false-flag interval (0 false flags in 100 clean packs bounds the rate
at about 3.7%, against 27.8% for 10).

### Real-format set

Ten fictional stays typed onto a discharge card that a TPA publishes for hospitals
([Standard Discharge Card](https://www.paramounttpa.com/Home/images/Download/Standard_Discharge_Card.pdf)),
each with a bill in a different layout from the synthetic packs: two pages, a discount and an
advance taken off, GST. The expected issue for each case is written in
`src/daava_darpan/synth/forms.py` before any model reads it: a blank signature box under a
printed name, no stamp, a bill whose discharge date differs, a wrong total, room rent over the
limit, a tests-only stay, a long-standing condition in the history, and three with nothing to
ask. The card is not copied into this repository. This downloads it and a published sample
summary, checks both against pinned SHA-256 hashes, renders them at 150 dpi and writes the
packs:

```
uv run --with pypdfium2==5.13.0 python -m daava_darpan.published --out data/published
```

The packs can also be printed and photographed with a phone, which gives the photo condition
real paper, light and angle instead of a simulation; that has not been done yet.

## Data

No real discharge summary, bill, Aadhaar, PAN or bank record belongs in this repository. The
documents stored here are synthetic. The held-out tests use documents their owners publish:
the Paramount TPA Standard Discharge Card, MediKloud's discharge summary format (its filled
example, a fictional patient), and SmartDoc-QA by Nayef, Luqman, Prum, Eskenazi, Chazalon and
Ogier ([zenodo.org/records/5293201](https://zenodo.org/records/5293201), CC BY 4.0). They are
downloaded at run time and not copied here.

The receipt benchmark uses SROIE (Huang et al., ICDAR 2019 Robust Reading Challenge on Scanned
Receipts OCR and Information Extraction; no licence stated, used for evaluation only) and CORD
v2 (Park et al., "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing", NeurIPS 2019
Document Intelligence Workshop, [github.com/clovaai/cord](https://github.com/clovaai/cord), CC BY
4.0), test splits only. Nothing is trained on any of these sets. In the recorded Tesseract text,
people's names (cashiers, salespeople, one name printed atop two receipts) are replaced with `X`
and email addresses with `[email]`; no date or total read by the baseline changes.

The model is BharatGen's Patram 1.5 ([bharatgenai/Patram1.5-7B](https://huggingface.co/bharatgenai/Patram1.5-7B),
Apache 2.0), quantised to 4-bit nf4 when loaded; its weights are not copied here. Tesseract OCR
is Apache 2.0.
