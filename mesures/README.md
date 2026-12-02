# Travail de Sami

Le code utilise MNIST (784 entrees, couche cachee de 64 neurones, 10 sorties).
Les sorties sont dans `results/mnist/`. Les resultats versionnes et le notebook
ci-dessous sont des **archives Digits** : la campagne MNIST de 60 modeles reste
a executer. Les anciens checkpoints ne peuvent pas etre reutilises sur MNIST.
Les mesures parcourent les donnees par lots pour limiter la memoire.

Comme Mathys : les explications sont dans les notebooks et les fonctions dans les fichiers Python.

## À ouvrir

- [Exemples 1D](../theorie/Sami_step1.ipynb) : perte, pente et courbure.
- [Expériences](Sami_experiences.ipynb) : coupe de loss, contrôle E3 et analyse MLP.

## Refaire les expériences

Depuis la racine du projet :

```bash
python -m mesures.e3
python -m mesures.campagne_sami
python -m mesures.analyse_e1 --input results/mnist/campagne_sami/e1_runs.csv
```

La campagne lance 60 MLP et sauvegarde leurs poids dans `results/mnist/campagne_sami/`.
Elle utilise l'entraînement de Sami en attendant le code commun de Mathys.

## Vérifier le code

```bash
python -m unittest mesures.test_platitude mesures.test_analyse_e1 -v
```

Une petite sharpness signifie une faible sensibilité des poids.
Cela ne suffit pas à prouver une meilleure généralisation.
La synthèse et les limites sont à la fin du notebook d'expériences.

## Interface commune

Comme les fonctions de `donnees/` de Saad, les mesures reçoivent des tenseurs
et utilisent un générateur local, sans modifier les données ni les poids.

```python
from mesures.platitude import sharpness
from mesures.coupe_loss import loss_slice

s = sharpness(model, (x_train, y_train), r=0.05, K=20, seed=0, mode="element")
curve = loss_slice(model, (x_train, y_train), seed=0)
```

Les entrées et le modèle doivent avoir le même dtype et être sur le même
device. La campagne mesure en `float64` pour limiter les annulations numériques.
`sharpness` renvoie une hausse moyenne de cross-entropy, pas un maximum dans
une boule. Le mode `tenseur` sert de contre-exemple dans E3.

## Passer les modèles à Saad pour E2

Après exécution de la campagne MNIST, les 60 poids et historiques seront dans
`results/mnist/campagne_sami/` (ignoré par Git). Un clone neuf doit les générer avec
la commande de campagne ci-dessus, ou recevoir ce dossier séparément.
Le CSV produit contient le nom du checkpoint de chaque essai.

Après entraînement MNIST et calibration des shifts :

```python
from donnees.chargement import load_splits
from donnees.shifts import apply_shift
from mesures.checkpoints import load_mlp
from experiment import evaluate

model = load_mlp("results/mnist/campagne_sami/seed0_lr0.1_batch16.pt")
x_test, y_test = load_splits()["test"]
clean_accuracy = evaluate(model, (x_test, y_test))[1]
shift_accuracy = sum(
    evaluate(model, (apply_shift(x_test, "bruit", 2, seed), y_test))[1]
    for seed in range(5)
) / 5
drop = clean_accuracy - shift_accuracy
```

Répéter pour les trois shifts et les trois sévérités, avec les mêmes graines
pour chaque modèle. Les accuracies et la baisse sont des proportions ;
multiplier par 100 pour obtenir des points de pourcentage. La calibration
est refaite sur la validation MNIST avec `python -m donnees.calibration`. E2 et son interprétation restent à Saad.

## Archives Digits à relire

Les CSV et configurations conservés sont dans `resultats/campagne_sami/`
et `resultats/sami_e3/`, les figures dans `figures/sami_*.png`.
Pour refaire seulement l'analyse des résultats versionnés :

```bash
python -m mesures.analyse_e1 --input resultats/campagne_sami/e1_runs.csv
```

La campagne atteint le seuil pour 55 modèles sur 60. Les cinq échecs
(`lr=0.02`, `batch_size=256`) restent dans le bilan. Les statistiques E1
excluent ces échecs et utilisent un bootstrap par graines, exploratoire.
Les configurations conservent le commit et les empreintes des sources utilisées :
les runs initiaux ont été exécutés avec des modifications locales (`dirty=true`).

| Issue Sami | Livrable individuel | Périmètre retenu pour la relecture |
| --- | --- | --- |
| #1 | Notebook 1D, module et figures PNG/PDF | Pente, courbure, lien avec la Hessienne de Mathys |
| #4 | Sharpness, coupe et tests de restauration | Contrôle E3 en complément |
| #8 | 60 MLP, configurations, poids locaux et CSV | CNN facultatif dans le protocole proposé #19 |
| #10 | Analyse E1, baselines, IC et figure | E2 attribuée à Saad dans #19 |
| #15 | Extension PACS non réalisée | Retirée du périmètre individuel suivant la proposition #19 |
| #16 | Théorie, limites et trame orale dans le notebook | Contribution à intégrer à la synthèse commune |

La clôture des issues individuelles ne vaut pas validation scientifique par
le groupe. La PR de Sami porte la relecture : validation du périmètre #19,
compatibilité avec l'entraînement commun de Mathys, intégration avec Saad,
synthèse commune et présentation restent à valider ensemble.

Vérifications du 1er décembre 2026 : les deux notebooks Sami s'exécutent sans
erreur, les neuf tests passent, les splits sont identiques à ceux de la branche
`saad` (`4b794d1`) et les 60 checkpoints reproduisent les losses train,
accuracies test et sharpness du CSV. Le module et le notebook 2D présents sont
identiques à ceux de la branche `mathys` (`430895d`). Ces contrôles techniques
ne remplacent pas la relecture par Mathys et Saad.
