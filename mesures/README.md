# Contribution Sami — MNIST terminée et livrée

**60 MLP entraînés, 60 convergés, 60 checkpoints rechargés et vérifiés.**
E1, les mesures de platitude, la coupe de loss et E3 complet sont exécutés sur MNIST.
Le [notebook](Sami_experiences.ipynb) présente la théorie, les vrais résultats et leurs limites.
Pour Saad, l'entrée pratique est [SAAD_MNIST.md](../SAAD_MNIST.md).

## Résultats

- Kendall tau-b global sharpness / accuracy test : **−0,392**, IC bootstrap
  exploratoire **[−0,535 ; −0,268]**, 2 000 rééchantillonnages par graines entières.
- Accuracies test : **97,31 % à 97,79 %**. Losses finales : **0,00407 à 0,01000**.
  Le seuil d'arrêt ne donne donc pas des losses strictement égales.
- À lr et batch simultanément fixés : tau **−0,293**, IC **[−0,708 ; 0]**.
  L'association au-delà des hyperparamètres n'est pas établie par ce contrôle.
- Prédiction hors graine : Ridge fixée à alpha=1, baseline log(lr), log(batch)
  et interaction ; l'ajout de la sharpness réduit la MSE moyenne de **18,7 %**,
  avec un gain sur quatre graines sur cinq. Contrôle exploratoire, folds dépendants.
- E3 : loss train **0,006858** après 16 époques ; 20 tirages par condition.
  Écart maximal de logits **5,15 × 10⁻¹⁴**, ratio élémentaire 1, ratio par tenseur
  jusqu'à **539 478,86**, à fonction identique.

Ces résultats soutiennent une association dans cette grille, sans prouver une causalité,
une supériorité prédictive générale, ou une robustesse aux changements d'images.
Le contrôle à batch fixé n'est pas concluant pour les batchs 16 et 256.

## Protocole

MNIST, MLP 784 → 64 → 10 ReLU, SGD sans momentum. Split fixe : 50 000 train,
10 000 validation, 10 000 test officiel. Pixels /255 ; graine de split 42.
Grille lr {0,02 ; 0,05 ; 0,1 ; 0,2} × batch {16 ; 64 ; 256} × graines 0..4.
Arrêt en fin d'époque à loss train ≤ 0,01, plafond 3 000 époques.

Sharpness : moyenne symétrisée de la hausse de cross-entropy sur tout le train,
bruit élémentaire relatif, r=0,05, K=20, graine de mesure 0, calcul en float64.
Les poids, buffers et modes sont restaurés ; RNG local ; losses calculées par lots.
Une coupe garde une seule direction. E3 ne garantit l'invariance que sous les
changements d'échelle positifs des neurones ReLU.

## Livrables versionnés

- `resultats/mnist/campagne_sami/` : 60 poids `.pt`, historiques, fiches individuelles,
  `e1_runs.csv`, configuration complète, coupe, manifeste SHA-256 et vérification.
- `resultats/mnist/analyse_e1/` : `e1_statistics.json`, `controls.json`, `e1.png`.
- `resultats/mnist/e3/` : CSV, configuration, figure et vérification contre le MLP E1 de référence.
- `resultats/mnist/verification_e2/` : test d'intégration E2 sur un modèle, explicitement partiel.
- `theorie/Sami_step1.ipynb` : théorie 1D et lien à la Hessienne de Mathys.

Les huit sources numériques ont les mêmes empreintes pour les cinq workers ; elles
correspondent au commit `7475ee3`. Les configurations d'origine sont conservées.
Les dernières graines indiquent `dirty=true` parce que les fichiers de livraison
étaient en cours de rédaction, sans modification des sources numériques.

## Vérifier et utiliser sans réentraîner

```bash
pip install -r requirements.txt
python -m mesures.livraison_mnist --verify-only
python -m donnees.evaluation_e2
python -m unittest discover -v
```

La vérification recharge tous les poids et reproduit les losses et accuracies sur
les trois splits, avec tolérance 1e-7. `verification.json` conserve aussi les empreintes
des tenseurs et les versions utilisées. `requirements-mnist-lock.txt` fixe l'environnement CPU.
Le test E2 partiel couvre neuf conditions × cinq graines ; l'analyse H2 reste à Saad.

## Refaire E1 et E3

```bash
python -m mesures.campagne_sami
python -m mesures.analyse_e1
python -m mesures.controle_hyperparametres --input results/mnist/campagne_sami/e1_runs.csv --output results/mnist/analyse_e1/controls.json
python -m mesures.e3
```

Sorties par défaut dans `results/mnist/`, ignoré par Git. Utiliser `--resume` pour
reprendre les runs complets vérifiés ; la reprise refuse un protocole ou des sources
incompatibles. Une interruption au milieu d'un run relance ce run, sans recommencer
les runs déjà finalisés. Un autre `--output` permet une nouvelle campagne indépendante.

Pour reproduire la répartition sur cinq workers, exécuter pour chaque graine :

```bash
python -m mesures.campagne_sami --seeds 0 --output results/mnist/worker_seed0 --resume
# Répéter pour les graines 1, 2, 3 et 4, puis :
python -m mesures.livraison_mnist
python -m mesures.analyse_e1 --input resultats/mnist/campagne_sami/e1_runs.csv --output resultats/mnist/analyse_e1
python -m mesures.controle_hyperparametres
```

Les notebooks nécessitent `pip install -r requirements-notebooks.txt`.
`python -m mesures.generer_notebook_mnist` reconstruit le notebook à partir des livrables.
Le rapport LaTeX et son PDF restent locaux dans `rapports/`, conformément au périmètre individuel.

## Périmètre et passage au groupe

Les volets individuels théorie, mesures, campagne MLP, E1 et rédaction sont livrés
sur MNIST. Le CNN et les extensions hors MNIST ne font pas partie de cette campagne.
La relecture humaine et l'executive summary collectif restent des travaux du groupe ;
ils ne sont pas déclarés validés au nom de Mathys ou Saad. Les travaux numériques
de Mathys restent sa contribution ; l'interface d'entraînement autonome utilisée ici
est explicitement documentée.

Les anciennes expériences sont conservées dans `archives/` et les anciens dossiers
de résultats pour la traçabilité ; elles ne servent ni aux résultats ni au rapport MNIST.
