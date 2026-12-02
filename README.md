# Do flat minima generalize better?

Projet HDDL : on cherche si un réseau moins sensible aux petites variations de ses poids prédit mieux.

## Notre travail

- **Mathys** : exemples 2D et entraînement commun.
- **Sami** : exemples 1D, mesures de platitude et analyse.
- **Saad** : images modifiées et robustesse.

Le protocole utilise maintenant **MNIST** : images 28 × 28, MLP 784 → 64 (ReLU) → 10.
Le train officiel est séparé en 50 000 images d'entraînement et 10 000 de validation
(stratification, graine 42). Les 10 000 images du test officiel sont conservées intactes.

## Installation

```bash
pip install -r requirements.txt
python experiment.py --epochs 1 --seeds 0 --batches 64 --perturbations 1
```

Le premier lancement télécharge MNIST dans `data/` (ignoré par Git).
Le chargement est commun à toutes les expériences : `donnees.chargement.load_splits()`.
Les nouvelles sorties vont dans `results/mnist/`.

Pour E2, lancer `python -m donnees.calibration`, puis `python -m donnees.figure_shifts`.
Les sévérités sont recalibrées sur la validation MNIST ; les valeurs Digits ne sont pas réutilisées.
Voir [les données et shifts](donnees/README.md) et [les mesures](mesures/README.md).

**Archives Digits :** les résultats E1/E3 déjà versionnés dans `resultats/campagne_sami/`
et `resultats/sami_e3/`, ainsi que le notebook archivé `mesures/archives/Sami_experiences_digits.ipynb`,
décrivent les anciennes expériences Digits. Leurs conclusions ne sont pas des résultats MNIST.
La campagne complète MNIST est maintenant exécutée : **60/60 modèles convergés**,
poids et métriques vérifiés dans `resultats/mnist/`. Le notebook courant présente MNIST ;
sa version antérieure est dans `mesures/archives/`. Les exemples théoriques 1D/2D restent valables.

**Pour Saad : [modèles prêts et commandes E2](SAAD_MNIST.md).** Aucun réentraînement
n'est nécessaire. E1 donne tau = −0,392, IC exploratoire [−0,535 ; −0,268] ;
les limites et contrôles sont dans [mesures/README.md](mesures/README.md).

Tests : `python -m unittest discover -v` (les tests de données utilisent MNIST et son cache local).

## Où regarder ?

- `theorie/` : exemples et articles.
- `mesures/` : [travail de Sami](mesures/README.md).
- `resultats/` et `figures/` : résultats conservés.
- `experiment.py` : premier prototype.

Les essais locaux et les poids sont dans `results/`, ignoré par Git.
