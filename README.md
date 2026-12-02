# Do flat minima generalize better?

Projet HDDL : on cherche si un réseau moins sensible aux petites variations de ses poids prédit mieux.

## Notre travail

- **Mathys** : exemples 2D et entraînement commun.
- **Sami** : exemples 1D, mesures de platitude et analyse.
- **Saad** : images modifiées et robustesse.

Le [protocole proposé](https://github.com/samichaquir/Projet_HDDL_flat_minima/issues/19) utilise un MLP sur les chiffres `digits`.

## Installation

```bash
pip install -r requirements.txt
```

## Où regarder ?

- `theorie/` : exemples et articles.
- `mesures/` : [travail de Sami](mesures/README.md).
- `resultats/` et `figures/` : résultats conservés.
- `experiment.py` : premier prototype.

Les essais locaux et les poids sont dans `results/`, ignoré par Git.
