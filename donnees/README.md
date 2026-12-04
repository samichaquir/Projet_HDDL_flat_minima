# Données et robustesse E2 — MNIST

E2 évalue les **60 MLP convergés**, sans réentraînement, sous neuf conditions
(bruit, translation, contraste × trois sévérités). Voir le
[protocole commun](../PROTOCOLE.md) et les [commandes de reproduction](#reproduire-e2).

## Données et transformations

`donnees.chargement.load_splits()` retourne les couples `(x, y)` pour train,
validation et test : respectivement 50 000, 10 000 et 10 000 images.
Pixels /255, forme `(N, 784)`, labels entiers ; split stratifié de graine 42.
Le test officiel est intact. Le cache local est `data/`.

`donnees.shifts.apply_shift(x, kind, severity, seed)` conserve la forme,
les entrées et le RNG global. La sévérité zéro est l'identité.

- **Bruit :** gaussien d'écart-type σ, avec clipping dans [0, 1].
- **Translation :** direction cardinale aléatoire par image, interpolation
  sous-pixel et remplissage par zéro, sans bouclage.
- **Contraste :** `m + c * (x - m)`, m étant la moyenne des pixels de l'image.

Les labels sont conservés, sous l'hypothèse que les chiffres restent lisibles.
Ces corruptions ne garantissent pas à elles seules un covariate shift strict.
Tous les modèles voient les mêmes images pour les graines de shift 0..4.
Les répétitions du contraste, déterministe, sont identiques.

## Calibration déjà livrée

`configs/shifts.json` est **figé pour E2**. La référence (lr 0,1, batch 64,
graine 0) atteint une loss train de 0,009670 en 42 époques et 97,50 % d'accuracy
validation. Les cibles de baisse 5, 15 et 30 points sont approchées sur la
validation uniquement, avec dix graines ; aucun réglage n'utilise le test.

| Transformation | Paramètres S1 / S2 / S3 | Baisses validation (points) |
|---|---|---|
| Bruit σ | 0,18 / 0,26 / 0,35 | 4,79 / 15,56 / 29,33 |
| Translation d (pixels) | 1,3 / 1,9 / 2,5 | 4,87 / 15,18 / 29,06 |
| Contraste c | 0,51 / 0,41 / 0,34 | 5,13 / 15,49 / 28,92 |

`python -m donnees.calibration` recalcule et remplace cette calibration : ce
n'est pas une étape préalable à E2. Un autre environnement peut déplacer le choix
d'une sévérité. La grille visuelle est dans `figures/shifts_grille.png`.
Les configurations Digits sont archivées et rejetées par le pipeline MNIST.

## Résultats E2

Critère principal : baisse moyenne d'accuracy sur les neuf conditions, par modèle.
Les données et statistiques complètes sont dans `resultats/mnist/e2/` :
540 lignes agrégées, 2 700 évaluations et `e2_statistics.json`.

| Association avec la sharpness | Global : τ [IC exploratoire 95 %] | Même lr et batch : τ stratifié [IC] |
|---|---|---|
| Baisse moyenne | +0,542 [+0,478 ; +0,789] | −0,367 [−0,667 ; −0,042] |
| Accuracy modifiée moyenne | −0,550 [−0,792 ; −0,481] | +0,350 [0 ; +0,667] |

Le tiers le plus plat perd en moyenne **14,56 points**, contre **22,53** pour le
plus pointu. Mais l'association change de signe à lr et batch simultanément fixés.
H2 n'est donc pas soutenue au-delà des hyperparamètres dans cette grille.
Les résultats par transformation diffèrent : pour la baisse, le τ stratifié vaut
+0,383 en translation S1 ; les neuf comparaisons restent secondaires.

η/B et la norme des poids ont des associations globales plus fortes en valeur
absolue avec la baisse (τ = −0,632 et −0,603) que la sharpness. Cela ne démontre
pas une meilleure prédiction hors échantillon ni une explication causale.

Les IC rééchantillonnent les cinq graines d'entraînement entières, 2 000 fois,
sur un test fixe. Ils sont exploratoires et parfois asymétriques ; les comparaisons
multiples ne sont pas corrigées. Le changement de signe est compatible avec un
effet de confusion des hyperparamètres, sans l'identifier causalement.
Figures : `figures/e2_tau.png`, `figures/e2_scatter.png` et `figures/e2_scatter_es.png`.

## Label shift : résultat analytique

Si les proportions des classes changent mais pas p(x|y), l'accuracy devient
la somme des accuracies par classe pondérées par les nouvelles proportions.
La balanced accuracy reste leur moyenne non pondérée et ne change pas.
Aucune expérience séparée de label shift n'est revendiquée.

## Reproduire E2

### Commandes depuis la racine

```bash
pip install -r requirements.txt
python -m mesures.livraison_mnist --verify-only
python -m donnees.evaluation_e2 --output results/mnist/e2
python -m donnees.analyse_e2 --e2 results/mnist/e2/e2_runs.csv --output results/mnist/e2/e2_statistics.json
python -m donnees.figures_e2 --e2 results/mnist/e2/e2_runs.csv --stats results/mnist/e2/e2_statistics.json --output results/mnist/e2/figures
```

Pour un essai partiel, ajouter `--max-models 1` à l'évaluation et choisir un autre
dossier. Un seul modèle ne permet pas de mener l'analyse statistique complète.

### Fichiers et unités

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
