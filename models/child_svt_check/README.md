# Supraventricular tachycardia of a child (D441) - work in progress, switched off (`pipeline.CHILD_SVT = False`)

`child_svt_d441.onnx` (weights in 16 bits): mean logit of four small CNN + GRU networks (seeds 31-34 of D431, trained on adults)
trained further on children, patients of odd numbers only: ZZU-pECG (figshare 27078763, CC BY 4.0) and the Leipzig Heart Center
ECG database (PhysioNet, ODC-By). Input as `models/af_check`. Wired in `cardiolens.ml.child_svt_check`, used by
`pipeline._child_svt`. No patient data from the site. It is not a substitute for a cardiologist's reading.
