# Provenance des resultats

- `mnist/campagne_sami/` : 60 MLP MNIST converges, poids, historiques et verification.
- `mnist/analyse_e1/` : analyses E1 MNIST, controles et figure.
- `mnist/e3/` : controle E3 complet MNIST, K=20, modele converge.
- `mnist/e2/` : campagne complète E2, 60 modèles, 540 conditions et 2 700 évaluations.
- `mnist/verification_e2/` : test d'integration sur un seul modele, pas une analyse H2.

- `archives_digits/campagne/` et `archives_digits/e3/` : archives Digits (MLP 64-64-10).
- `archives_digits/calibration_shifts.csv` : ancienne calibration Digits, conservee avec
  `configs/shifts_digits.json` et `figures/archives_digits/`.
- `calibration_shifts.csv` : calibration courante MNIST, decrite dans
  `configs/shifts.json` (MLP 784-64-10).
- Les relances locales E1/E3 sont ecrites dans `results/mnist/`, ignore par Git.

Les anciennes statistiques Digits ne sont pas transposables a MNIST.
Pour reproduire exactement les archives Digits, utiliser le commit c5f04ac.
