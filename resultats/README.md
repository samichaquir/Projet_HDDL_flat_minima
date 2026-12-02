# Provenance des resultats

- `campagne_sami/` et `sami_e3/` : archives Digits (MLP 64-64-10).
- `digits/calibration_shifts.csv` : ancienne calibration Digits, conservee avec
  `configs/shifts_digits.json` et `figures/digits/`.
- `calibration_shifts.csv` : calibration courante MNIST, decrite dans
  `configs/shifts.json` (MLP 784-64-10).
- Les nouveaux entrainements E1/E3 sont ecrits dans `results/mnist/`, ignore par Git.

Les anciennes statistiques Digits ne sont pas transposables a MNIST.
Pour reproduire exactement les archives Digits, utiliser le commit c5f04ac.
