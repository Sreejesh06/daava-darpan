## Smoke test, Patram 1.5 nf4

| Metric | overall (n=2 packs) | render (n=1 packs) | simulated_photo (n=1 packs) |
| --- | --- | --- | --- |
| coverage | 100.0% [100.0%, 100.0%] (n=32) | 100.0% [100.0%, 100.0%] (n=16) | 100.0% [100.0%, 100.0%] (n=16) |
| accepted_accuracy | 100.0% [100.0%, 100.0%] (n=32) | 100.0% [100.0%, 100.0%] (n=16) | 100.0% [100.0%, 100.0%] (n=16) |
| system_accuracy | 100.0% [100.0%, 100.0%] (n=32) | 100.0% [100.0%, 100.0%] (n=16) | 100.0% [100.0%, 100.0%] (n=16) |
| wrong_among_accepted | 0.0% [0.0%, 0.0%] (n=32) | 0.0% [0.0%, 0.0%] (n=16) | 0.0% [0.0%, 0.0%] (n=16) |
| review_share | 0.0% [0.0%, 0.0%] (n=32) | 0.0% [0.0%, 0.0%] (n=16) | 0.0% [0.0%, 0.0%] (n=16) |
| abstain_share | 0.0% [0.0%, 0.0%] (n=32) | 0.0% [0.0%, 0.0%] (n=16) | 0.0% [0.0%, 0.0%] (n=16) |
| history_line_recall | 100.0% [100.0%, 100.0%] (n=4) | 100.0% [100.0%, 100.0%] (n=2) | 100.0% [100.0%, 100.0%] (n=2) |
| bill_line_recall | 100.0% [100.0%, 100.0%] (n=12) | 100.0% [100.0%, 100.0%] (n=6) | 100.0% [100.0%, 100.0%] (n=6) |
| issue_recall | - (n=0) | - (n=0) | - (n=0) |
| flag_precision | - (n=0) | - (n=0) | - (n=0) |
| false_flag_pack_rate | 0.0% [0.0%, 65.8%] (n=2) | 0.0% [0.0%, 79.3%] (n=1) | 0.0% [0.0%, 79.3%] (n=1) |
| cannot_read_rate | 0.0% [0.0%, 65.8%] (n=2) | 0.0% [0.0%, 79.3%] (n=1) | 0.0% [0.0%, 79.3%] (n=1) |

Single-read and two-read `coverage` are not comparable: one read has no second read to disagree with. Compare them on `wrong_among_accepted` and `issue_recall`.

95% intervals: Wilson for issue recall and clean-pack rates; for the rest, a bootstrap that resamples whole packs.

Per field (overall, scalar fields; a name read from two page kinds counts both):

| Field | n | coverage | accepted_accuracy | system_accuracy |
| --- | --- | --- | --- | --- |
| admission_date | 4 | 100.0% [100.0%, 100.0%] (n=4) | 100.0% [100.0%, 100.0%] (n=4) | 100.0% [100.0%, 100.0%] (n=4) |
| bill_date | 2 | 100.0% [100.0%, 100.0%] (n=2) | 100.0% [100.0%, 100.0%] (n=2) | 100.0% [100.0%, 100.0%] (n=2) |
| diagnosis | 2 | 100.0% [100.0%, 100.0%] (n=2) | 100.0% [100.0%, 100.0%] (n=2) | 100.0% [100.0%, 100.0%] (n=2) |
| discharge_date | 4 | 100.0% [100.0%, 100.0%] (n=4) | 100.0% [100.0%, 100.0%] (n=4) | 100.0% [100.0%, 100.0%] (n=4) |
| doctor_signature | 4 | 100.0% [100.0%, 100.0%] (n=4) | 100.0% [100.0%, 100.0%] (n=4) | 100.0% [100.0%, 100.0%] (n=4) |
| hospital_stamp | 4 | 100.0% [100.0%, 100.0%] (n=4) | 100.0% [100.0%, 100.0%] (n=4) | 100.0% [100.0%, 100.0%] (n=4) |
| onset | 2 | 100.0% [100.0%, 100.0%] (n=2) | 100.0% [100.0%, 100.0%] (n=2) | 100.0% [100.0%, 100.0%] (n=2) |
| patient_name | 2 | 100.0% [100.0%, 100.0%] (n=2) | 100.0% [100.0%, 100.0%] (n=2) | 100.0% [100.0%, 100.0%] (n=2) |
| prescription_date | 2 | 100.0% [100.0%, 100.0%] (n=2) | 100.0% [100.0%, 100.0%] (n=2) | 100.0% [100.0%, 100.0%] (n=2) |
| room_days | 2 | 100.0% [100.0%, 100.0%] (n=2) | 100.0% [100.0%, 100.0%] (n=2) | 100.0% [100.0%, 100.0%] (n=2) |
| room_rent_per_day | 2 | 100.0% [100.0%, 100.0%] (n=2) | 100.0% [100.0%, 100.0%] (n=2) | 100.0% [100.0%, 100.0%] (n=2) |
| total | 2 | 100.0% [100.0%, 100.0%] (n=2) | 100.0% [100.0%, 100.0%] (n=2) | 100.0% [100.0%, 100.0%] (n=2) |

| Speed | Value |
|---|---|
| Model calls timed | 16 |
| Seconds per call (mean / p50 / p95) | 10.36 / 7.53 / 22.06 |
| Seconds per page (2.67 calls a page) | 27.66 |
| Pages per minute | 2.17 |
| USD per 1000 pages | n/a |
| Model load (seconds) | 150.6 |
