Baseline / HFlip / Ensemble 50:50 comparisons on VAL only.
Source: existing val_per_image.csv, 382 validation entries.
Selection (seed=42): top 3 improvements vs BOTH single models, top 3 regressions vs BOTH, 3 random <1% cases, and 1 random case from each other GT-area band.
Prediction probabilities were recomputed from already cached DINOv3 validation features and two frozen SimpleDecoder weights.
Each selected image's TP/FP/FN was checked against the saved CSV.
Predictions use the same probability threshold 0.5.
Red overlays mark foreground GT/predicted pixels respectively.
The original RGB pictures are resized to 256x256 for display.
Selection is descriptive and biased by construction; images cannot substitute for full-set metrics or independent test evaluation.
No test data, training, weight change, or DINOv3 extraction occurred.
