# Do flat minima generalize better?

**[Lire l'executive summary (2 pages, PDF)](Executive_Summary.pdf)**

[Protocole](PROTOCOLE.md) · [E1 / E3](mesures/README.md) · [E2](donnees/README.md) ·
[Compléments de Mathys](modeles/README.md) · [Vérifications automatiques](https://github.com/samichaquir/Projet_HDDL_flat_minima/actions/workflows/verification.yml)

La sensibilité locale des poids (sharpness `S_r`) explique-t-elle la généralisation et la robustesse au-delà du taux d'apprentissage `η` et de la taille de batch `B` ?

- **H1 (généralisation, E1) :** association attendue négative entre `S_r` et l'accuracy sur le test propre.
- **H2 (robustesse sous shift, E2) :** association attendue positive entre `S_r` et la baisse moyenne d'accuracy sur neuf conditions de corruption.

Sur 60 MLP MNIST convergés (`η × B × 5 graines`), la réponse courte est nuancée (IC exploratoires à 95 % par bootstrap sur les 5 graines d'entraînement) :

- **E1 (test propre) :** `τ = −0,392` `[−0,535 ; −0,268]` en global, mais `τ = −0,293` `[−0,708 ; 0,000]` à `(η, B)` fixés ; l'accuracy test des 60 modèles ne varie que de `97,31 %` à `97,79 %` (écarts de quelques dixièmes de point) et l'apport indépendant de `S_r` n'est pas établi.
- **E2 (neuf shifts) :** `τ = +0,542` `[+0,478 ; +0,789]` en global (baisse moyenne de 14,56 pts pour le tiers le plus plat contre 22,53 pts pour le plus pointu), mais `τ = −0,367` `[−0,667 ; −0,042]` à `(η, B)` fixés ; le signe s'inverse et H2 n'est pas soutenue au-delà des hyperparamètres.
- **E3 (réparamétrisation ReLU) :** à fonction identique (écart maximal de logits `5,15 × 10⁻¹⁴`), la mesure élémentaire reste constante (ratio `1,000`) tandis que la mesure par tenseur est multipliée jusqu'à `539 478,86`.

## Par où commencer

1. **[Executive_Summary.pdf](Executive_Summary.pdf)** : synthèse de deux pages couvrant question, protocole, E1, E2, E3 et limites.
2. **[PROTOCOLE.md](PROTOCOLE.md)** : définition commune des données, de la grille `(η, B)`, de `S_r`, des shifts et des tests statistiques.
3. **[mesures/README.md](mesures/README.md)** et **[mesures/e1_e3_mnist.ipynb](mesures/e1_e3_mnist.ipynb)** : résultats détaillés E1, contrôles par hyperparamètres et contrôle E3.
4. **[donnees/README.md](donnees/README.md)** : calibration des shifts sur validation, campagne E2 (2 700 évaluations) et analyse statistique.
5. **Code et vérification :** `modeles/`, `mesures/`, `donnees/` et la section [Reproduire](#reproduire) ci-dessous.

## Critères d'évaluation et repères dans le dépôt

| Critère | Où le trouver (fichier et section) |
|---|---|
| Cadrage et hypothèses (H1, H2, E3) | [Executive_Summary.pdf](Executive_Summary.pdf) (*Question et hypothèses*, p. 1) ; [PROTOCOLE.md](PROTOCOLE.md) (*Question et critères*) |
| Revue de littérature (question non tranchée) | [theorie/bibliographie.md](theorie/bibliographie.md) (*Noyau principal*, *Références complémentaires*, *Ce qui n'est pas tranché*) ; [theorie/minima_1d.md](theorie/minima_1d.md) |
| Méthodologie (baselines, contrôles, stochasticité) | [PROTOCOLE.md](PROTOCOLE.md) (*Données et entraînement*, *Sharpness et E3*, *E2 et statistiques*) ; [mesures/README.md](mesures/README.md) ; [donnees/README.md](donnees/README.md) |
| Analyse, incertitudes et limites | [Executive_Summary.pdf](Executive_Summary.pdf) (*E1*, *E2*, *E3*, *Conclusion*, pp. 1–2) ; [mesures/e1_e3_mnist.ipynb](mesures/e1_e3_mnist.ipynb) ; [donnees/README.md](donnees/README.md) (*Résultats E2*) |
| Code, vérification et reproductibilité | Section [Reproduire](#reproduire) ; [requirements-mnist-lock.txt](requirements-mnist-lock.txt) ; tests `**/test_*.py` ; [campagne_sami/verification.json](resultats/mnist/campagne_sami/verification.json) ; [e2/verification.json](resultats/mnist/e2/verification.json) |
| Executive summary (2 pages) et source | [Executive_Summary.pdf](Executive_Summary.pdf) ; [executive_summary/README.md](executive_summary/README.md) et [executive_summary/Executive_Summary.tex](executive_summary/Executive_Summary.tex) |

## Résultats de l'executive summary : commandes et fichiers

| Résultat présenté | Commande qui le produit (sortie dans `results/`) | Fichier versionné |
|---|---|---|
| **E1** : `τ` global (`−0,392`) et baselines E1 | `python -m mesures.analyse_e1 --input resultats/mnist/campagne_sami/e1_runs.csv --output results/mnist/analyse_e1` | [e1_statistics.json](resultats/mnist/analyse_e1/e1_statistics.json) |
| **E1** : `τ` stratifié (`−0,293`) et Ridge hors graine (`−18,7 %` MSE) | `python -m mesures.controle_hyperparametres --input resultats/mnist/campagne_sami/e1_runs.csv --output results/mnist/analyse_e1/controls.json` | [controls.json](resultats/mnist/analyse_e1/controls.json) |
| **E2** : 540 lignes agrégées et 2 700 évaluations (60 MLP × 9 shifts × 5 graines) | `python -m donnees.evaluation_e2 --output results/mnist/e2` | [e2_runs.csv](resultats/mnist/e2/e2_runs.csv) |
| **E2** : `τ` global (`+0,542`), `τ` stratifié (`−0,367`), tertiles (`14,56` vs `22,53` pts) et baselines (`η/B : −0,632` ; norme : `−0,603` ; updates : `+0,184`) | `python -m donnees.analyse_e2 --e2 results/mnist/e2/e2_runs.csv --output results/mnist/e2/e2_statistics.json` | [e2_statistics.json](resultats/mnist/e2/e2_statistics.json) |
| **E3** : ratios élémentaire (`1,000`) vs tenseur (`926,93` ; `539 478,86`) et écart logits (`5,15 × 10⁻¹⁴`) | `python -m mesures.e3 --output results/mnist/e3` | [e3.csv](resultats/mnist/e3/e3.csv) |
| Figure de synthèse E1/E2 et macros LaTeX | `python executive_summary/construire.py` | [synthese.png](executive_summary/figures/synthese.png), [chiffres.tex](executive_summary/chiffres.tex) |

## Arborescence du dépôt

**Cœur du projet (campagne commune MNIST, 60 MLP, E1, E2, E3)**
- [Executive_Summary.pdf](Executive_Summary.pdf) et [executive_summary/](executive_summary/README.md) : synthèse de 2 pages, source LaTeX et script `construire.py`.
- [PROTOCOLE.md](PROTOCOLE.md) : protocole commun figé pour MNIST (données, grille, mesure, statistiques).
- [configs/shifts.json](configs/shifts.json) : paramètres figés des 9 conditions de shift, calibrés sur validation uniquement.
- `modeles/` (`mlp.py`, `evaluation.py`, `test_mnist.py`) : architecture MLP `784 → 64 (ReLU) → 10` et évaluation commune.
- [mesures/](mesures/README.md) : sharpness `S_r` (`platitude.py`), campagne des 60 MLP (`campagne_sami.py`), vérificateur (`livraison_mnist.py`), analyses E1/E3 et notebook [e1_e3_mnist.ipynb](mesures/e1_e3_mnist.ipynb).
- [donnees/](donnees/README.md) : chargement MNIST (`chargement.py`), shifts (`shifts.py`), calibration, évaluation, analyse et figures E2.
- [resultats/](resultats/README.md) : 60 checkpoints `.pt` et résultats finaux versionnés (`mnist/campagne_sami/`, `mnist/analyse_e1/`, `mnist/e2/`, `mnist/e3/`).
- `figures/` : figures MNIST versionnées (grille de shifts et figures E2).
- `theorie/` : [bibliographie.md](theorie/bibliographie.md), papiers de référence (`papiers/`) et théorie 1D ([minima_1d.md](theorie/minima_1d.md), [minima_1d.ipynb](theorie/minima_1d.ipynb)).
- `experiment.py` : prototype de la première expérience (batchs 16, 128 et 512, perturbations des poids) ; ses fonctions `load_data` et `evaluate` sont réutilisées par `mesures/campagne_sami.py`, `mesures/e3.py` et `donnees/test_donnees.py`, et son empreinte SHA-256 est enregistrée dans `resultats/mnist/campagne_sami/config.json`.
- `requirements*.txt` : fichiers de dépendances (minimal, versions figées CPU, notebooks).

**Compléments (études de Mathys, protocole distinct, chiffres non agrégés avec E1/E2)**

Le [guide des compléments](modeles/README.md) précise leur ordre de lecture, leur
exécution et les limites des résultats enregistrés, notamment des chronométrages.

- [theorie/courbure_2d_hessienne.ipynb](theorie/courbure_2d_hessienne.ipynb) et `theorie/utils_courbure_2d.py` : courbure 2D et spectre de la Hessienne.
- [modeles/complement_batch_a_mises_a_jour_fixees.ipynb](modeles/complement_batch_a_mises_a_jour_fixees.ipynb), [complement_mlp_cnn_shifts.ipynb](modeles/complement_mlp_cnn_shifts.ipynb) et [complement_convergence_cout.ipynb](modeles/complement_convergence_cout.ipynb) (avec `utils_*.py`) : études complémentaires MLP/CNN sur sous-ensemble MNIST avec normalisation et budget de mises à jour différents.

**Archives (phase exploratoire Digits, non transposables à MNIST)**
- `resultats/archives_digits/`, `figures/archives_digits/`, `configs/shifts_digits.json` et [mesures/archives/e1_e3_digits.ipynb](mesures/archives/e1_e3_digits.ipynb) : conservés pour traçabilité de l'étape préliminaire sur Digits (`MLP 64-64-10`, voir [resultats/README.md](resultats/README.md)) ; les scripts MNIST rejettent ces configurations.

## Reproduire

### Environnement

Trois fichiers de dépendances selon l'usage :
- **Minimal** ([requirements.txt](requirements.txt)) : `pip install -r requirements.txt`
- **Versions exactes de référence (Python 3.11 CPU)** ([requirements-mnist-lock.txt](requirements-mnist-lock.txt)) : `pip install -r requirements-mnist-lock.txt`
- **Pour exécuter les notebooks** ([requirements-notebooks.txt](requirements-notebooks.txt)) : `pip install -r requirements-notebooks.txt`

MNIST est téléchargé automatiquement dans `data/` au premier chargement. Toutes les relances ci-dessous écrivent dans `results/` (ignoré par Git) et n'écrasent pas `resultats/`.

Après installation des dépendances des notebooks, `python scripts/verifier_depot.py`
vérifie leurs structures, les liens locaux et l'intégration des utilitaires de Mathys
sans entraînement. La CI exécute aussi les 31 tests unitaires et vérifie les 60
checkpoints sur chaque push vers `main` et chaque pull request. Elle ne relance pas
les campagnes longues des compléments.

### Commandes et durées mesurées sur CPU, depuis un clone neuf

| Étape | Commande | Durée (CPU) | Sortie |
|---|---|---|---|
| 1. Tests unitaires (31 tests) | `python -m unittest discover -v` | ≈ 11 s (avec téléchargement MNIST ; < 1 s en cache) | stdout |
| 2. Vérification des 60 checkpoints | `python -m mesures.livraison_mnist --verify-only` | ≈ 9 s | stdout |
| 3. Analyse E1 (associations + figure) | `python -m mesures.analyse_e1 --input resultats/mnist/campagne_sami/e1_runs.csv --output results/mnist/analyse_e1` | ≈ 13 s | `results/mnist/analyse_e1/` |
| 4. Contrôle E1 à `(η, B)` fixés et Ridge | `python -m mesures.controle_hyperparametres --input resultats/mnist/campagne_sami/e1_runs.csv --output results/mnist/analyse_e1/controls.json` | ≈ 1 s | `results/mnist/analyse_e1/controls.json` |
| 5. Évaluation E2 (60 MLP × 9 shifts × 5 graines) | `python -m donnees.evaluation_e2 --output results/mnist/e2` | ≈ 42 s | `results/mnist/e2/` |
| 6. Statistiques E2 (2 000 bootstrap) | `python -m donnees.analyse_e2 --e2 results/mnist/e2/e2_runs.csv --output results/mnist/e2/e2_statistics.json` | ≈ 86 s | `results/mnist/e2/e2_statistics.json` |
| 7. Figures E2 | `python -m donnees.figures_e2 --e2 results/mnist/e2/e2_runs.csv --stats results/mnist/e2/e2_statistics.json --output results/mnist/e2/figures` | ≈ 3 s | `results/mnist/e2/figures/` |
| 8. Contrôle E3 (réentraîne 1 MLP) | `python -m mesures.e3 --output results/mnist/e3` | ≈ 51 s | `results/mnist/e3/` |
| 9. Campagne complète des 60 MLP (optionnelle) | `python -m mesures.campagne_sami --output results/mnist/campagne_sami` | ≈ 5 h 40 de calcul CPU cumulé (somme de la colonne `seconds` de `e1_runs.csv`, machine de référence) | `results/mnist/campagne_sami/` |

Les étapes 3 à 6 s'appuient sur les 60 checkpoints versionnés et reproduisent exactement les JSON/CSV de `resultats/mnist/`. L'étape 8 réentraîne un MLP (16 époques) : le ratio par tenseur varie légèrement selon la version CPU de PyTorch (par ex. `521 177,67` sous PyTorch 2.10 contre `539 478,86` sous PyTorch 2.13 de référence), tandis que la mesure élémentaire reste constante à `1,000`.

### Reconstruire l'executive summary

1. Extraire les chiffres et la figure (≈ 1 s ; **réécrit les fichiers versionnés** `executive_summary/chiffres.tex` et `executive_summary/figures/synthese.png`) :
   ```bash
   python executive_summary/construire.py
   ```
2. Compiler le PDF de 2 pages :
   - avec Tectonic (non chronométré ; réécrit `Executive_Summary.pdf` à la racine) :
     ```bash
     tectonic executive_summary/Executive_Summary.tex --outdir .
     ```
   - alternative avec `pdflatex` (≈ 1 s pour deux passes et copie à la racine) :
     ```bash
     (cd executive_summary && pdflatex Executive_Summary.tex && pdflatex Executive_Summary.tex) && cp executive_summary/Executive_Summary.pdf Executive_Summary.pdf
     ```

> **Noms historiques.** Les chemins `resultats/mnist/campagne_sami/`, `mesures/campagne_sami.py` et `experiment.py` n'ont pas été renommés après la réorganisation : les noms de checkpoints sont inscrits dans les CSV versionnés (`e1_runs.csv`, `e2_runs.csv`), les empreintes SHA-256 des sources numériques sont enregistrées dans `resultats/mnist/campagne_sami/config.json`, et `experiment.py` est le prototype de la première expérience (batchs 16, 128 et 512, perturbations des poids) dont les fonctions `load_data` et `evaluate` sont réutilisées par `mesures/campagne_sami.py`, `mesures/e3.py` et `donnees/test_donnees.py`.

## Contributions et limites principales

- **Mathys :** courbure 2D et études complémentaires MLP/CNN, sous un protocole distinct.
- **Sami :** théorie 1D, mesures, campagne des 60 MLP, E1, E3 et livraison.
- **Saad :** transformations, calibration initiale, campagne et analyse E2.

Limites majeures (détail dans [Executive_Summary.pdf](Executive_Summary.pdf), p. 2) :
- **Portée empirique :** 5 graines d'entraînement, une seule architecture MLP, un seul split train/validation et un jeu de test fixe ; les IC bootstrap sont exploratoires et les comparaisons multiples ne sont pas corrigées.
- **Absence d'identification causale :** ni le critère d'arrêt (`loss train ≤ 0,01`, qui n'égalise pas les losses finales) ni les corrélations de rang ne permettent d'isoler causalement l'effet de `S_r` de celui des hyperparamètres `(η, B)`.
- **Validité des corruptions et portée de E3 :** les shifts synthétiques conservent les labels sans garantir un covariate shift strict ni la lisibilité de chaque chiffre ; l'invariance démontrée en E3 porte sur les échelles positives ReLU, pas sur toute réparamétrisation.
