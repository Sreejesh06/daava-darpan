## real-format: Patram 1.5 nf4, answers recorded at 9729131, scored at e7f78b9

| Metric | overall (n=10 packs) | render (n=10 packs) |
| --- | --- | --- |
| coverage | 98.6% [96.4%, 100.0%] (n=140) | 98.6% [96.4%, 100.0%] (n=140) |
| accepted_accuracy | 99.3% [97.8%, 100.0%] (n=138) | 99.3% [97.8%, 100.0%] (n=138) |
| system_accuracy | 97.9% [95.7%, 99.3%] (n=140) | 97.9% [95.7%, 99.3%] (n=140) |
| wrong_among_accepted | 0.7% [0.0%, 2.2%] (n=138) | 0.7% [0.0%, 2.2%] (n=138) |
| review_share | 1.4% [0.0%, 3.6%] (n=140) | 1.4% [0.0%, 3.6%] (n=140) |
| abstain_share | 0.0% [0.0%, 0.0%] (n=140) | 0.0% [0.0%, 0.0%] (n=140) |
| history_line_recall | 100.0% [100.0%, 100.0%] (n=10) | 100.0% [100.0%, 100.0%] (n=10) |
| bill_line_recall | 100.0% [100.0%, 100.0%] (n=45) | 100.0% [100.0%, 100.0%] (n=45) |
| issue_recall | 100.0% [64.6%, 100.0%] (n=7) | 100.0% [64.6%, 100.0%] (n=7) |
| flag_precision | 87.5% [62.5%, 100.0%] (n=8) | 87.5% [62.5%, 100.0%] (n=8) |
| false_flag_pack_rate | 33.3% [6.1%, 79.2%] (n=3) | 33.3% [6.1%, 79.2%] (n=3) |
| cannot_read_rate | 66.7% [20.8%, 93.9%] (n=3) | 66.7% [20.8%, 93.9%] (n=3) |
| recall: bill_total_mismatch | 100.0% [20.7%, 100.0%] (n=1) | 100.0% [20.7%, 100.0%] (n=1) |
| recall: date_mismatch | 100.0% [20.7%, 100.0%] (n=1) | 100.0% [20.7%, 100.0%] (n=1) |
| recall: investigation_only | 100.0% [20.7%, 100.0%] (n=1) | 100.0% [20.7%, 100.0%] (n=1) |
| recall: missing_signature | 100.0% [20.7%, 100.0%] (n=1) | 100.0% [20.7%, 100.0%] (n=1) |
| recall: missing_stamp | 100.0% [20.7%, 100.0%] (n=1) | 100.0% [20.7%, 100.0%] (n=1) |
| recall: ped_phrase | 100.0% [20.7%, 100.0%] (n=1) | 100.0% [20.7%, 100.0%] (n=1) |
| recall: room_rent_over_limit | 100.0% [20.7%, 100.0%] (n=1) | 100.0% [20.7%, 100.0%] (n=1) |

Single-read and two-read `coverage` are not comparable: one read has no second read to disagree with. Compare them on `wrong_among_accepted` and `issue_recall`.

95% intervals: Wilson for issue recall and clean-pack rates; for the rest, a bootstrap that resamples whole packs.

Per field (overall, scalar fields; a name read from two page kinds counts both):

| Field | n | coverage | accepted_accuracy | system_accuracy |
| --- | --- | --- | --- | --- |
| admission_date | 20 | 100.0% [100.0%, 100.0%] (n=20) | 100.0% [100.0%, 100.0%] (n=20) | 100.0% [100.0%, 100.0%] (n=20) |
| bill_date | 10 | 100.0% [100.0%, 100.0%] (n=10) | 100.0% [100.0%, 100.0%] (n=10) | 100.0% [100.0%, 100.0%] (n=10) |
| diagnosis | 10 | 100.0% [100.0%, 100.0%] (n=10) | 100.0% [100.0%, 100.0%] (n=10) | 100.0% [100.0%, 100.0%] (n=10) |
| discharge_date | 20 | 100.0% [100.0%, 100.0%] (n=20) | 100.0% [100.0%, 100.0%] (n=20) | 100.0% [100.0%, 100.0%] (n=20) |
| doctor_signature | 10 | 100.0% [100.0%, 100.0%] (n=10) | 100.0% [100.0%, 100.0%] (n=10) | 100.0% [100.0%, 100.0%] (n=10) |
| hospital_stamp | 20 | 100.0% [100.0%, 100.0%] (n=20) | 100.0% [100.0%, 100.0%] (n=20) | 100.0% [100.0%, 100.0%] (n=20) |
| onset | 10 | 80.0% [50.0%, 100.0%] (n=10) | 87.5% [60.0%, 100.0%] (n=8) | 70.0% [40.0%, 90.0%] (n=10) |
| patient_name | 10 | 100.0% [100.0%, 100.0%] (n=10) | 100.0% [100.0%, 100.0%] (n=10) | 100.0% [100.0%, 100.0%] (n=10) |
| room_days | 10 | 100.0% [100.0%, 100.0%] (n=10) | 100.0% [100.0%, 100.0%] (n=10) | 100.0% [100.0%, 100.0%] (n=10) |
| room_rent_per_day | 10 | 100.0% [100.0%, 100.0%] (n=10) | 100.0% [100.0%, 100.0%] (n=10) | 100.0% [100.0%, 100.0%] (n=10) |
| total | 10 | 100.0% [100.0%, 100.0%] (n=10) | 100.0% [100.0%, 100.0%] (n=10) | 100.0% [100.0%, 100.0%] (n=10) |

| Speed | Value |
|---|---|
| Model calls timed | 52 |
| Seconds per call (mean / p50 / p95) | 12.48 / 13.34 / 18.57 |
| Seconds per page (2.48 calls a page) | 30.94 |
| Pages per minute | 1.94 |
| USD per 1000 pages | n/a |
