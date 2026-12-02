# Saad : les modèles MNIST sont prêts pour E2

La contribution individuelle de Sami est exécutée sur MNIST : **60/60 MLP convergés**,
mesure de platitude avec 20 bruits, analyse E1 et contrôle E3 complet. Tu peux travailler
sur E2 **sans réentraîner**. Tous les checkpoints sont dans ce dépôt, environ 12,4 Mo au total.

## Démarrage

Depuis la racine du dépôt à jour :

```bash
pip install -r requirements.txt
python -m mesures.livraison_mnist --verify-only
python -m donnees.evaluation_e2
```

Le premier chargement télécharge MNIST dans `data/`. Pour reproduire l'environnement
CPU exact utilisé, les versions sont dans `requirements-mnist-lock.txt` (Python 3.11).
Le contrôle de livraison vérifie les empreintes des 60 checkpoints et reproduit leurs
losses et accuracies train/validation/test. Les empreintes des splits sont enregistrées.

Test rapide, **partiel**, sur un seul modèle :

```bash
python -m donnees.evaluation_e2 --max-models 1 --output results/mnist/e2_rapide
```

Ce test a été exécuté sur les neuf conditions et les cinq graines : les sorties
de contrôle sont dans `resultats/mnist/verification_e2/`. Elles ne sont pas une
analyse complète E2 et ne doivent pas être utilisées pour conclure sur H2.

## Fichiers à utiliser

| Fichier | Contenu |
|---|---|
| `resultats/mnist/campagne_sami/*.pt` | 60 `state_dict` PyTorch, un fichier par modèle |
| `resultats/mnist/campagne_sami/e1_runs.csv` | Identité, métriques propres, sharpness, convergence, nom et SHA-256 du checkpoint |
| `resultats/mnist/campagne_sami/config.json` | Architecture, grille, seuil, graines, sources et provenance des workers |
| `resultats/mnist/campagne_sami/*_history.csv` | Loss train, époque et nombre de mises à jour |
| `resultats/mnist/campagne_sami/verification.json` | 60 rechargements contrôlés et empreintes des données |
| `resultats/mnist/campagne_sami/manifest_sha256.json` | Empreintes de tous les fichiers livrés dans la campagne |
| `configs/shifts.json` | Sévérités recalibrées sur la validation MNIST |
| `resultats/mnist/analyse_e1/` | Analyses et figure de Sami pour E1 |
| `resultats/mnist/e3/` | Contrôle d'invariance complet et sa vérification contre le checkpoint E1 |

Les métadonnées des dernières graines peuvent porter `dirty=true` : les fichiers
de livraison et de rapport ont été préparés pendant les entraînements. **Les empreintes
des huit sources numériques sont identiques pour les cinq workers**, sur le commit
`7475ee3`. Les configurations originales sont conservées ; les fichiers numériques
n'ont pas été modifiés pendant la campagne.

## Contrat commun

- MLP **784 → 64 (ReLU) → 10**, CPU, float32 pour les prédictions.
- Train 50 000 / validation 10 000, split stratifié du train officiel (graine 42).
  Test officiel de 10 000 images inchangé ; pixels divisés par 255.
- Grille : lr 0,02 / 0,05 / 0,1 / 0,2 × batch 16 / 64 / 256 × graines 0 à 4.
- SGD sans momentum ; arrêt en fin d'époque à loss train ≤ 0,01, plafond 3 000 époques.
- Sharpness : bruit élémentaire relatif, rayon 0,05, K=20, graine de mesure 0,
  modèle et calculs de loss en float64, moyenne symétrisée sur tout le train.
- Charger les modèles avec `mesures.checkpoints.load_mlp` ; ne pas reconstruire
  une autre architecture et ne pas réentraîner avant E2.

```python
from donnees.chargement import load_splits
from donnees.shifts import apply_shift
from mesures.checkpoints import load_mlp
from modeles.evaluation import evaluate

model = load_mlp("resultats/mnist/campagne_sami/seed0_lr0.1_batch16.pt")
x, y = load_splits()["test"]
clean = evaluate(model, (x, y))[1]
shifted = evaluate(model, (apply_shift(x, "bruit", 2, seed=0), y))[1]
drop = clean - shifted
```

## Sorties du runner et analyse à mener

Le runner complet crée dans `results/mnist/e2/` :

- `e2_runs.csv` : **540 lignes**, une par modèle × shift × sévérité ; accuracy
  propre, moyenne et écart-type des accuracies décalées, baisse moyenne, sharpness.
- `e2_draws.csv` : **2 700 lignes**, détail des cinq graines de shift pour chaque condition.
- `config.json` : graines, empreintes de la campagne et des sévérités, indicateur
  `complete_campaign` (false pour le test sur un modèle).

Le runner construit les images modifiées une seule fois par condition et les réutilise
pour chaque modèle. Les étiquettes restent identiques. La baisse est **accuracy propre
moins accuracy sous shift**, en proportions ; multiplier par 100 donne des points.
Une baisse négative est conservée. L'écart-type des cinq répétitions est descriptif,
pas un intervalle de confiance.

Pour H2, comparer sharpness et baisse par shift/sévérité, avec Kendall tau-b, puis
examiner les hyperparamètres. Conserver les configurations appariées dans le bootstrap
par graine d'entraînement ; les cinq graines de shift ne constituent pas cinq nouveaux
modèles indépendants. Ne pas recalibrer les sévérités sur le test. La calibration est
déjà faite ; l'analyse et l'interprétation de H2 restent ta contribution.

## Résultat E1 de Sami à reprendre dans la synthèse

Sur les 60 MLP convergés, tau global = **−0,392**, IC exploratoire **[−0,535 ; −0,268]**.
L'accuracy test va de **97,31 % à 97,79 %**. À lr et batch simultanément fixés,
tau = −0,293 avec IC [−0,708 ; 0] : l'apport au-delà des hyperparamètres n'est pas établi.
La comparaison prédictive hors graine est exploratoire. Aucun de ces résultats E1
ne démontre la robustesse aux shifts : c'est précisément le rôle d'E2.
