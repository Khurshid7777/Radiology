# Possible pre-excitation (D429) — only ADDS a line "check the delta wave"

`wpw_check_d429.onnx` (weights in 16 bits): mean logit of four small 1-D CNNs (seeds 11-14) over the median beat of the 12
leads (-320 ... +440 ms around R, 250 Hz, uV / 500) and 12 masks. Trained by `tools/wpw_check/train.py` on open records:
Chapman / Ningbo, PTB-XL, Georgia; 149 records with pre-excitation, 7 370 without. No patient data from the site.
Wired in `cardiolens.ml.wpw_check`; used by `pipeline._possible_wpw` at P >= 0.7. The code `possible_wpw` is read by no other
rule, alert or ST context. Tuning and acceptance — DECISIONS D429. **Switched off (`pipeline.WPW_NET`): it did not pass the acceptance.** It is not a substitute for a cardiologist's reading.
