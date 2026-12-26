# Possible atrial / other supraventricular tachycardia (D431) - only ADDS a line "check the P waves"

`svt_check_d431.onnx` (weights in 16 bits): mean logit of four small CNN + GRU networks (seeds 31-34) over 12 leads x 10 s at
100 Hz and 12 masks of the printed part. Trained by `tools/svt_check/train.py` on open records: Chapman / Ningbo (numbers not
divisible by 4), CPSC-2018, PTB-XL; 772 records with a supraventricular tachycardia, 20 801 without; atrial flutter left out.
No patient data from the site. Wired in `cardiolens.ml.svt_check`; used by `pipeline._possible_svt` at P >= 0.35 and 100/min
or more. The code `possible_svt` is read by no other rule, alert or ST context. Switch: `pipeline.SVT_NET` (off: NOT
accepted, on Georgia only 5 of 41 lines were right, DECISIONS D431). It is not a substitute for a cardiologist's reading.
