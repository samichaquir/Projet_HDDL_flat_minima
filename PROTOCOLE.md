# Protocole commun — MNIST

## Question et critères

La sensibilité des poids est-elle associée à la généralisation et à la robustesse
au-delà du taux d'apprentissage η et de la taille de batch B ? Une sharpness plus
petite signifie une moindre sensibilité selon la définition ci-dessous.

- **E1 / H1 :** association attendue négative entre sharpness et accuracy test.
- **E2 / H2 :** association attendue positive entre sharpness et baisse moyenne
  d'accuracy sur les neuf conditions de shift.
- **E3 :** à fonction identique, tester la dépendance de la mesure aux coordonnées.

Une association globale seule ne démontre pas un apport au-delà de η et B.
Un intervalle contenant zéro rend le contrôle non concluant ; il ne réfute pas
automatiquement l'hypothèse. Les expériences et analyses restent exploratoires.

## Données et entraînement

MNIST : pixels /255, MLP 784 → 64 (ReLU) → 10, SGD sans momentum.
Le train officiel est séparé en 50 000 images train et 10 000 validation
(stratification, graine 42). Les 10 000 images du test officiel sont conservées.

Grille : η ∈ {0,02 ; 0,05 ; 0,1 ; 0,2} × B ∈ {16 ; 64 ; 256} × graines 0..4.
À graine fixée, même initialisation. Arrêt à la première fin d'époque où la
cross-entropy train ≤ 0,01, avec plafond de 3 000 époques. Ce seuil **n'égalise
ni les losses finales ni le nombre de mises à jour**. Les 60 modèles convergent.

## Sharpness et E3

Pour z gaussien standard, δ = r |w| ⊙ z. La mesure est la moyenne de
`(L(w + δ) + L(w − δ))/2 − L(w)` sur K = 20 tirages, avec r = 0,05,
graine de mesure 0, loss sur tout le train en float64. Ce rayon est un écart-type,
pas une borne. Ce n'est ni une maximisation dans une boule ni un calcul de Hessienne.

E3 multiplie les poids entrants et le biais de chaque neurone caché par une
échelle positive, et divise ses poids sortants par cette échelle. La fonction
reste identique. Les mêmes bruits comparent mesure élémentaire et mesure par tenseur
pour des échelles entre 0,1 et 10, puis entre 0,01 et 100.

## E2 et statistiques

Bruit, translation sous-pixel et contraste, chacun à trois sévérités. Les paramètres
de `configs/shifts.json` sont calibrés sur la validation pour viser des baisses
de 5, 15 et 30 points, puis figés. Tous les modèles partagent les mêmes images et
graines de shift 0..4 ; les labels sont conservés. Ces corruptions synthétiques ne
garantissent pas mathématiquement un covariate shift strict ni la lisibilité de
chaque chiffre. Aucune recalibration sur le test.

La baisse vaut accuracy propre moins accuracy modifiée, en proportions. Le critère
E2 principal est la moyenne des neuf conditions par modèle. Les conditions séparées
et les baselines sont secondaires. Les graines de shift ne sont pas des modèles
indépendants ; le contraste est déterministe.

Kendall τ-b traite les ex æquo. Le bootstrap rééchantillonne **les cinq graines
d'entraînement entières**, avec toutes leurs configurations, 2 000 fois (graine 0).
Les IC à 95 % sont exploratoires sur un test fixe. Le τ stratifié ne compare que
les paires de même η et même B. Les baselines sont norme des poids, η/B et nombre
de mises à jour ; un |τ| plus grand est une association plus forte, pas une preuve
de meilleure prédiction hors échantillon. E1 comporte aussi une Ridge hors graine.

## Périmètre et livraison

Les résultats E1/E2/E3 de la synthèse utilisent les mêmes 60 MLP. Les études de
Mathys sur un sous-ensemble MNIST, un MLP plus large et un CNN ont un autre protocole
et ne sont pas agrégées avec cette grille. Les résultats Digits sont archivés.

Le livrable collectif est `Executive_Summary.pdf` (deux pages), avec sa source
LaTeX dans `executive_summary/`. L'issue #19 annonce le rendu le 8 décembre à midi
et une présentation de 12 minutes ; la relecture collective et la répétition
restent des étapes humaines, non remplacées par les tests automatiques.
