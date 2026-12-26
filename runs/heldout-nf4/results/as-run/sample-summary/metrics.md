## sample-summary: Patram 1.5 nf4, code 9729131

| Metric | overall (n=1 packs) | render (n=1 packs) |
| --- | --- | --- |
| coverage | 100.0% [100.0%, 100.0%] (n=10) | 100.0% [100.0%, 100.0%] (n=10) |
| accepted_accuracy | 90.0% [90.0%, 90.0%] (n=10) | 90.0% [90.0%, 90.0%] (n=10) |
| system_accuracy | 90.0% [90.0%, 90.0%] (n=10) | 90.0% [90.0%, 90.0%] (n=10) |
| wrong_among_accepted | 10.0% [10.0%, 10.0%] (n=10) | 10.0% [10.0%, 10.0%] (n=10) |
| review_share | 0.0% [0.0%, 0.0%] (n=10) | 0.0% [0.0%, 0.0%] (n=10) |
| abstain_share | 0.0% [0.0%, 0.0%] (n=10) | 0.0% [0.0%, 0.0%] (n=10) |
| history_line_recall | 0.0% [0.0%, 0.0%] (n=1) | 0.0% [0.0%, 0.0%] (n=1) |
| bill_line_recall | - (n=0) | - (n=0) |
| issue_recall | 60.0% [23.1%, 88.2%] (n=5) | 60.0% [23.1%, 88.2%] (n=5) |
| flag_precision | 60.0% [60.0%, 60.0%] (n=5) | 60.0% [60.0%, 60.0%] (n=5) |
| false_flag_pack_rate | - (n=0) | - (n=0) |
| cannot_read_rate | - (n=0) | - (n=0) |
| recall: missing_signature | 100.0% [20.7%, 100.0%] (n=1) | 100.0% [20.7%, 100.0%] (n=1) |
| recall: missing_stamp | 66.7% [20.8%, 93.9%] (n=3) | 66.7% [20.8%, 93.9%] (n=3) |
| recall: ped_phrase | 0.0% [0.0%, 79.3%] (n=1) | 0.0% [0.0%, 79.3%] (n=1) |

Single-read and two-read `coverage` are not comparable: one read has no second read to disagree with. Compare them on `wrong_among_accepted` and `issue_recall`.

95% intervals: Wilson for issue recall and clean-pack rates; for the rest, a bootstrap that resamples whole packs.

Per field (overall, scalar fields; a name read from two page kinds counts both):

| Field | n | coverage | accepted_accuracy | system_accuracy |
| --- | --- | --- | --- | --- |
| admission_date | 1 | 100.0% [100.0%, 100.0%] (n=1) | 100.0% [100.0%, 100.0%] (n=1) | 100.0% [100.0%, 100.0%] (n=1) |
| discharge_date | 1 | 100.0% [100.0%, 100.0%] (n=1) | 100.0% [100.0%, 100.0%] (n=1) | 100.0% [100.0%, 100.0%] (n=1) |
| doctor_signature | 3 | 100.0% [100.0%, 100.0%] (n=3) | 100.0% [100.0%, 100.0%] (n=3) | 100.0% [100.0%, 100.0%] (n=3) |
| hospital_stamp | 3 | 100.0% [100.0%, 100.0%] (n=3) | 66.7% [66.7%, 66.7%] (n=3) | 66.7% [66.7%, 66.7%] (n=3) |
| onset | 1 | 100.0% [100.0%, 100.0%] (n=1) | 100.0% [100.0%, 100.0%] (n=1) | 100.0% [100.0%, 100.0%] (n=1) |
| patient_name | 1 | 100.0% [100.0%, 100.0%] (n=1) | 100.0% [100.0%, 100.0%] (n=1) | 100.0% [100.0%, 100.0%] (n=1) |

| Speed | Value |
|---|---|
| Model calls timed | 9 |
| Seconds per call (mean / p50 / p95) | 12.43 / 9.61 / 30.34 |
| Seconds per page (3 calls a page) | 37.28 |
| Pages per minute | 1.61 |
| USD per 1000 pages | n/a |
| Model load (seconds) | 37.0 |
