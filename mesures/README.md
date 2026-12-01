# Travail de Sami

Comme Mathys : les explications sont dans les notebooks et les fonctions dans les fichiers Python.

## À ouvrir

- [Exemples 1D](../theorie/Sami_step1.ipynb) : perte, pente et courbure.
- [Expériences](Sami_experiences.ipynb) : coupe de loss, contrôle E3 et analyse MLP.

## Refaire les expériences

Depuis la racine du projet :

```bash
python -m mesures.e3
python -m mesures.campagne_sami
python -m mesures.analyse_e1 --input results/campagne_sami/e1_runs.csv
```

La campagne lance 60 MLP et sauvegarde leurs poids dans `results/campagne_sami/`.
Elle utilise l'entraînement de Sami en attendant le code commun de Mathys.

## Vérifier le code

```bash
python -m unittest mesures.test_platitude mesures.test_analyse_e1 -v
```

Une petite sharpness signifie une faible sensibilité des poids.
Cela ne suffit pas à prouver une meilleure généralisation.
La synthèse et les limites sont à la fin du notebook d'expériences.
