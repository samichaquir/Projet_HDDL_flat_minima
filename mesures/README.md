# Mesures, E1 et E3 — contribution de Sami

**60 MLP MNIST entraînés, convergés et vérifiés.** Le
[notebook](Sami_experiences.ipynb) présente la théorie, les figures et les limites.
Le [protocole commun](../PROTOCOLE.md) fixe données, entraînement et statistiques.

## Résultats

| Mesure | Résultat MNIST |
|---|---|
| Sharpness / accuracy test | τ = −0,392 ; IC exploratoire [−0,535 ; −0,268] |
| Même lr et même batch | τ stratifié = −0,293 ; IC [−0,708 ; 0] |
| Accuracy test | 97,31 % à 97,79 % |
| Loss train finale | 0,00407 à 0,01000 : seuil commun, losses non égales |
| Prédiction hors graine | Ajouter la sharpness à une Ridge sur les hyperparamètres réduit la MSE moyenne de 18,7 %, sur 4 graines sur 5 |
| E3 | Écart maximal de logits 5,15 × 10⁻¹⁴ ; ratio élémentaire 1 ; ratio par tenseur jusqu'à 539 478,86 |

L'association globale ne démontre ni causalité ni apport indépendant des
hyperparamètres. Les IC à batch 16 et 256 fixés contiennent aussi zéro. La Ridge
(alpha = 1) utilise log(lr), log(batch) et leur interaction ; sa validation laisse
une graine entière de côté, avec normalisation ajustée sur les autres graines.
Les cinq folds sont dépendants et partagent le même test d'images.

## Mesure et contrôle

`platitude.py` mesure la hausse moyenne symétrisée de cross-entropy sur tout le
train : bruit élémentaire `r * abs(w) * z`, r = 0,05, K = 20, graine 0, float64.
Le rayon est un écart-type relatif, pas une borne ; les poids nuls restent nuls.
Paramètres, buffers et modes sont restaurés même en cas d'erreur ; RNG local.
`coupe_loss.py` garde une direction fixe : elle ne certifie pas toutes les directions.

`e3.py` rééchelonne les neurones ReLU par des facteurs positifs en compensant la
couche suivante. Le modèle de référence (graine 0, lr 0,1, batch 16) converge en
16 époques, loss 0,006858. L'invariance démontrée concerne cette famille de
transformations, pas toutes les réparamétrisations.

## Livrables et reproduction

- `resultats/mnist/campagne_sami/` : poids, historiques, métriques, coupe et manifeste.
- `resultats/mnist/analyse_e1/` : associations, contrôles et figure.
- `resultats/mnist/e3/` : contrôle complet et vérification contre le checkpoint E1.
- `theorie/Sami_step1.ipynb` : théorie 1D et lien avec la Hessienne 2D.

```bash
python -m mesures.livraison_mnist --verify-only
python -m mesures.analyse_e1 --input resultats/mnist/campagne_sami/e1_runs.csv --output results/mnist/analyse_e1
python -m mesures.controle_hyperparametres --output results/mnist/analyse_e1/controls.json
```

Pour refaire les calculs lourds : `python -m mesures.campagne_sami`, puis
`python -m mesures.e3`. Les sorties vont dans `results/mnist/`. `--resume` reprend
les runs complets vérifiés ; un run interrompu en cours est recommencé.
La reprise refuse les configurations ou sources incompatibles.

La livraison a assemblé cinq workers, un par graine. Les huit sources numériques
ont les mêmes empreintes et correspondent au commit `7475ee3`. Les indicateurs
`dirty=true` de certaines graines proviennent de la rédaction simultanée des
livrables ; les sources numériques n'ont pas changé. Les métriques des trois splits
sont reproduites à 1e-7 près et leurs empreintes sont enregistrées.

Les dépendances des notebooks sont dans `requirements-notebooks.txt` ;
`python -m mesures.generer_notebook_mnist` reconstruit le notebook.
Les résultats Digits restent [archivés](archives/Sami_experiences_digits.ipynb).
E2 est livré par Saad : [résultats](../donnees/README.md), [commandes](../donnees/README.md#reproduire-e2).
La synthèse collective est dans [Executive_Summary.pdf](../Executive_Summary.pdf).
