# Bibliographie du projet

Synthèse des références principales utilisées pour répondre à la question **« Do flat minima generalize better? »** et lien direct avec les issues du projet.

## 1. Noyau principal

### Hochreiter & Schmidhuber (1997) — *Flat Minima*
- **Référence :** *Flat Minima*, Neural Computation, 9(1):1–42, 1997 ([JKU ML Archive](https://ml.jku.at/publications/older/3304.pdf), première version : NIPS 1994).
- **Fichier local :** `theorie/papiers/hochreiter_1997_flat_minima.pdf`
- **Apport :** Formalise l'hypothèse des minima plats via le principe de longueur de description minimale (MDL) : un minimum plat tolère une faible précision sur les poids, ce qui correspond à un modèle de moindre complexité et limite le surapprentissage.
- **Issues associées :** `#1`, `#2`, `#16`.

### Keskar et al. (2017) — *On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima*
- **Référence :** N. S. Keskar, D. Mudigere, J. Nocedal, M. Smelyanskiy, P. T. P. Tang, *On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima*, ICLR 2017 ([arXiv:1609.04836](https://arxiv.org/abs/1609.04836)).
- **Fichier local :** `theorie/papiers/keskar_2017_large_batch.pdf`
- **Apport :** Montre expérimentalement que l'entraînement à grand batch tend à converger vers des minima plus pointus associés à un écart de généralisation plus élevé que l'entraînement à petit batch.
- **Issues associées :** `#4`, `#5`, `#7`, `#8`, `#10`, `#11`, `#17`.

### Dinh et al. (2017) — *Sharp Minima Can Generalize For Deep Nets*
- **Référence :** L. Dinh, R. Pascanu, S. Bengio, Y. Bengio, *Sharp Minima Can Generalize For Deep Nets*, ICML 2017 ([arXiv:1703.04933](https://arxiv.org/abs/1703.04933)).
- **Fichier local :** `theorie/papiers/dinh_2017_sharp_minima.pdf`
- **Apport :** Démontre que les mesures euclidiennes usuelles de courbure (valeurs propres / trace de la Hessienne) ne sont pas invariantes par réparamétrisation d'échelle dans les réseaux ReLU : on peut rendre un minimum arbitrairement pointu sans changer la fonction apprise ni sa généralisation.
- **Issues associées :** `#4`, `#10`, `#16`.

### Foret et al. (2021) — *Sharpness-Aware Minimization (SAM)*
- **Référence :** P. Foret, A. Kleiner, H. Mobahi, B. Neyshabur, *Sharpness-Aware Minimization for Efficiently Improving Generalization*, ICLR 2021 ([arXiv:2010.01412](https://arxiv.org/abs/2010.01412)).
- **Fichier local :** `theorie/papiers/foret_2021_sam.pdf`
- **Apport :** Relie platitude et généralisation dans un cadre PAC-Bayésien et propose SAM, un algorithme d'optimisation minimax qui pénalise la pire perte dans une boule de perturbation autour des poids.
- **Issues associées :** `#16` (état de l'art et ouverture algorithmique).

### Schliserman, Vansover-Hager & Koren (2026) — *Flat Minima and Generalization: Insights from Stochastic Convex Optimization*
- **Référence :** M. Schliserman, S. Vansover-Hager, T. Koren, *Flat Minima and Generalization: Insights from Stochastic Convex Optimization*, 2026 ([arXiv:2511.03548](https://arxiv.org/abs/2511.03548)).
- **Fichier local :** `theorie/papiers/schliserman_2026_sco_flat_minima.pdf`
- **Apport :** Nuance théorique récente : même en optimisation convexe stochastique lisse, un minimum empirique parfaitement plat (ou trouvé par SA-GD / SAM) peut généraliser moins bien qu'un minimum pointu ou que SGD standard.
- **Issues associées :** `#10`, `#16` (limites théoriques du lien platitude ↔ généralisation).

### Jiang et al. (2020) — *Fantastic Generalization Measures and Where to Find Them*
- **Référence :** Y. Jiang, B. Neyshabur, H. Mobahi, D. Krishnan, S. Bengio, *Fantastic Generalization Measures and Where to Find Them*, ICLR 2020 ([arXiv:1912.02178](https://arxiv.org/abs/1912.02178), [OpenReview](https://openreview.net/forum?id=SkxxtgHKPS)).
- **Apport :** Étude empirique à grande échelle évaluant plus de 40 mesures de complexité sur plus de 10 000 réseaux convolutifs (CIFAR-10, SVHN) en faisant varier systématiquement les hyperparamètres : elle révèle l'échec de nombreuses mesures fondées sur la norme (section 4.2), mais confirme l'efficacité des bornes PAC-Bayésiennes et des mesures de sharpness, en particulier celles tenant compte de la magnitude des paramètres (sections 4.3 et 5).
- **Lien avec nos résultats :** Justifie le recours au Kendall `τ`, au contrôle des hyperparamètres `(η, B)` en E1/E2 et à une perturbation relative à la magnitude des poids (`S_r`) ; sur notre grille MLP MNIST, la tendance globale suit le sens attendu mais le contrôle à `(η, B)` fixés ne suffit pas à isoler un effet indépendant.
- **Issues associées :** `#19`, `#26`.

### Cha et al. (2021) — *SWAD: Domain Generalization by Seeking Flat Minima*
- **Référence :** J. Cha, S. Chun, K. Lee, H.-C. Cho, S. Park, Y. Lee, S. Park, *SWAD: Domain Generalization by Seeking Flat Minima*, NeurIPS 2021 ([arXiv:2102.08604](https://arxiv.org/abs/2102.08604)).
- **Apport :** Montre théoriquement que la recherche de minima plats réduit l'écart de généralisation de domaine et propose SWAD (*Stochastic Weight Averaging Densely*), qui obtient un gain moyen de +1,6 % hors domaine sur cinq benchmarks (PACS, VLCS, OfficeHome, TerraIncognita, DomainNet) attribué à la platitude plutôt qu'à une meilleure généralisation en domaine.
- **Lien avec nos résultats :** Motive H2. Notre étude n'intervient pas sur la platitude : elle indique seulement que, dans notre grille, la sharpness mesurée ne prédit pas la robustesse au-delà de `(η, B)` (`τ` global `+0,542`, mais `τ` stratifié `−0,367`, avec une borne d'IC proche de 0 et un signe positif pour la translation). Tester SWAD ou SAM à `η/B` fixé serait l'expérience interventionnelle correspondante.
- **Issues associées :** `#19`, `#26`.

### Andriushchenko et al. (2023) — *A Modern Look at the Relationship between Sharpness and Generalization*
- **Référence :** M. Andriushchenko, F. Croce, M. Müller, M. Hein, N. Flammarion, *A Modern Look at the Relationship between Sharpness and Generalization*, ICML 2023 ([arXiv:2302.07011](https://arxiv.org/abs/2302.07011)).
- **Apport :** Étudie plusieurs définitions de sharpness adaptative (invariantes par réparamétrisation) dans des cadres modernes (ImageNet, CIFAR-10, fine-tuning CLIP et BERT) et observe que la sharpness corrèle surtout avec des paramètres d'entraînement comme le taux d'apprentissage plutôt qu'avec la généralisation, avec parfois une corrélation négative avec l'erreur hors distribution (des minima plus pointus généralisant mieux) et une forte dépendance de la mesure aux données.
- **Lien avec nos résultats :** Cohérent avec nos résultats E1 (IC stratifié atteignant zéro à `(η, B)` fixés) et E2 (inversion de signe du `τ` stratifié à `−0,367` sous shift, tandis que `η/B` domine en global), dans un cadre très différent (surtout des transformers, ImageNet, CLIP, BERT) ; notre MLP MNIST ne permet pas de généraliser au-delà.
- **Issues associées :** `#19`, `#26`.

## 2. Références complémentaires (à citer selon les besoins)

- **Li et al. (2018)** — *Visualizing the Loss Landscape of Neural Nets* (NeurIPS 2018, [arXiv:1712.09913](https://arxiv.org/abs/1712.09913)) : normalisation par filtre et coupes 1D/2D de la loss (`#4`).
- **Hoffer, Hubara & Soudry (2017)** — *Train longer, generalize better: closing the generalization gap in large batch training of neural networks* (NeurIPS 2017, [arXiv:1705.08741](https://arxiv.org/abs/1705.08741)) : comparaison des tailles de batch à nombre de mises à jour contrôlé (`#5`, `#11`).
- **Dziugaite & Roy (2017)** — *Computing Nonvacuous Generalization Bounds for Deep (Stochastic) Neural Networks* ([arXiv:1703.11008](https://arxiv.org/abs/1703.11008)) : bornes PAC-Bayes non-vacueuses (`#16`).
- **Petzka et al. (2021)** — *Relative Flatness and Generalization* (NeurIPS 2021) / **Kwon et al. (2021)** — *ASAM* (ICML 2021) : mesures et optimisation invariantes par changement d'échelle (`#16`).

## 3. Ce qui n'est pas tranché

La littérature ne tranche pas si la platitude cause une meilleure généralisation ou si elle reflète surtout les réglages d'optimisation et la géométrie propre aux données. D'un côté, des arguments théoriques (MDL : Hochreiter & Schmidhuber 1997 ; PAC-Bayes : Foret et al. 2021), une observation empirique sur les grands batchs (Keskar et al. 2017), des algorithmes dédiés (SAM : Foret et al. 2021 ; SWAD : Cha et al. 2021) et l'étude contrôlée de Jiang et al. (2020, sections 4.3 et 5) — qui place les mesures fondées sur la sharpness et PAC-Bayes parmi les plus prometteuses — vont dans le sens d'un lien positif entre platitude et généralisation. De l'autre, la non-invariance par réparamétrisation (Dinh et al. 2017), les contre-exemples en optimisation convexe (Schliserman et al. 2026) et l'étude d'Andriushchenko et al. (2023) montrent que la sharpness adaptative suit surtout le taux d'apprentissage dans les cadres modernes et peut même corréler en sens inverse avec l'erreur hors distribution. La question ouverte reste donc de savoir quelle définition de platitude prédit la généralisation et la robustesse au-delà des hyperparamètres, et dans quels régimes.
