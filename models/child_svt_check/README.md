# Supraventricular tachycardia of a child (D441)

`child_svt_long_d441.onnx` and `child_svt_beat_d441.onnx` (weights in 16 bits): each the mean logit of four small networks, over
12 leads x 10 s and over the median beats with the rate for the age. Trained on adults first (Chapman / Ningbo, CPSC-2018, PTB-XL),
then on children, patients of odd numbers only: ZZU-pECG (figshare 27078763, CC BY 4.0) and the Leipzig Heart Center ECG database
(PhysioNet, ODC-By). Trained by `tools/child_svt_check/train.py`, wired in `cardiolens.ml.child_svt_check`, used by
`pipeline._child_svt` up to 15 years of age, digital records only, from 220 a minute (under a year) or 180 (older): the acceptance was not
passed for slower attacks, and the rest is on the site by an exception of the owner. Switch: `pipeline.CHILD_SVT`. Results: DECISIONS D441.
No patient data from the site. It is not a substitute for a cardiologist's reading.
