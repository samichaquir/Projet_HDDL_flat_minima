# Reproduire E2 avec les modèles livrés

**E2 est exécuté sur les 60 MLP MNIST.** Les résultats sont dans
[donnees/README.md](donnees/README.md) ; le [protocole](PROTOCOLE.md) est commun
à E1 et E2. Aucun entraînement ni recalibrage n'est nécessaire.

## Commandes depuis la racine

```bash
pip install -r requirements.txt
python -m mesures.livraison_mnist --verify-only
python -m donnees.evaluation_e2 --output results/mnist/e2
python -m donnees.analyse_e2 --e2 results/mnist/e2/e2_runs.csv --output results/mnist/e2/e2_statistics.json
python -m donnees.figures_e2 --e2 results/mnist/e2/e2_runs.csv --stats results/mnist/e2/e2_statistics.json --output results/mnist/e2/figures
```

Pour un essai partiel, ajouter `--max-models 1` à l'évaluation et choisir un autre
dossier. Un seul modèle ne permet pas de mener l'analyse statistique complète.

## Fichiers et unités

- `resultats/mnist/campagne_sami/` : 60 poids `.pt`, historiques, `e1_runs.csv`,
  configuration, manifeste SHA-256 et vérification des métriques.
- `configs/shifts.json` : sévérités figées, calibrées sur la validation uniquement.
- `resultats/mnist/e2/` : 540 lignes agrégées, 2 700 évaluations par graine,
  configuration, statistiques et vérification de la campagne complète.
- `resultats/mnist/verification_e2/` : ancien test sur un modèle, conservé pour la traçabilité.

Le chargeur `mesures.checkpoints.load_mlp` restitue le MLP sur CPU en mode évaluation.
Tous les modèles voient les mêmes images modifiées par condition et graine.
La baisse est **accuracy propre − accuracy sous shift**, en proportions ; multiplier
par 100 donne des points. Les améliorations négatives sont conservées. L'écart-type
des cinq graines de shift est descriptif, pas un intervalle de confiance.

L'environnement CPU de référence figure dans `requirements-mnist-lock.txt`.
Les différences LF/CRLF peuvent modifier l'empreinte brute d'un JSON sans modifier
ses paramètres ; `resultats/mnist/e2/verification.json` documente ce cas.
