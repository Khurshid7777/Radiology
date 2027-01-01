# AF / flutter, or not (D426) — to doubt a named AF, and to hint at a missed one

`af_check_d426.onnx` (1.9 MB, weights in 16 bits): mean logit of four 1-D CNN + GRU networks (seeds 11-14, 237 k parameters
each). Input: 12 leads x 10 s at 100 Hz (0.5-40 Hz, uV / 250) and 12 masks of what a page prints. Trained by
`tools/af_check/train.py` on open records: Chapman / Ningbo (numbers not divisible by 4; Ningbo "flutter" labels left out, D40),
CPSC-2018 and 1 011 PTB-XL records (ids divisible by 4, patients with no other record). No patient data from the site.
Wired in `cardiolens.ml.af_check`. On the site: `pipeline._af_doubted_by_net` (D427) — below P 0.08 a confident AF is worded
as a possible one; its code and alerts stay. The stricter rule that removed the name (`_af_withdrawn_by_net`, D426) was not
accepted and is off. Tuning and acceptance — DECISIONS D426, D427. Above P 0.8, where
neither was named, `pipeline._af_missed_by_net` (D446) adds "possible flutter or AF, check".
