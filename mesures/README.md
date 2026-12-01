# Contribution Sami — protocole #19

L'[issue #19](https://github.com/samichaquir/Projet_HDDL_flat_minima/issues/19)
propose de recentrer le projet sur le MLP et trois expériences. La contribution
présente fournit la mesure et E3. Le runner E1 et l'entraînement commun reviennent
à Mathys ; les shifts E2 reviennent à Saad. Les illustrations de l'issue #1 restent
dans `theorie/`. La validation collective du protocole reste ouverte.

## Interface

```python
from mesures.platitude import sharpness
s = sharpness(model, (x_train, y_train), r=0.05, K=20, seed=0, mode="element")
```

La loss est l'entropie croisée moyenne, en mode évaluation. Le résultat est la
moyenne sur K bruits des hausses symétrisées autour des poids initiaux :
`(L(w + delta) + L(w - delta))/2 - L(w)`.

- `element` : `delta = r * abs(w) * z`, avec z gaussien standard indépendant.
- `tenseur` : `delta = r * norm(w) * z / norm(z)`, comme le prototype.

Les biais sont inclus. Les poids nuls restent nuls en mode élémentaire. Le code
restaure les poids, les buffers et les modes des modules, même en cas d'exception.
Un générateur local évite de perturber l'aléatoire d'entraînement. Les résultats
négatifs ne sont pas écrêtés. Le contrat cible le MLP déterministe du projet.

Attention : r n'a pas la même signification entre les modes. En mode élémentaire,
5 % est l'écart-type relatif du bruit sur chaque poids, pas une amplitude bornée.
E3 compare chaque mesure à elle-même après réparamétrisation ; les valeurs absolues
des deux modes ne sont pas directement comparables.

## Pourquoi l'invariance fonctionne

Pour des facteurs c_j strictement positifs, multiplier la ligne j de W1 et
le biais b1_j par c_j et diviser la colonne j de W2 par c_j conserve les logits,
car ReLU(c_j u) = c_j ReLU(u). Le biais de sortie reste inchangé.
Cette transformation est une multiplication diagonale positive T sur les poids.
Alors `abs(Tw) * z = T(abs(w) * z)` : avec les mêmes bruits, les modèles perturbés
restent équivalents pour chaque tirage et chaque signe. L'invariance vaut donc
aussi pour une moyenne finie, aux erreurs d'arrondi près.

Cela ne prouve pas une invariance à toutes les réparamétrisations ni un lien avec
la généralisation. Voir [Dinh et al.](https://arxiv.org/abs/1703.04933).

## Reproduire E3

Depuis la racine :

```bash
python -m unittest mesures.test_platitude -v
python -m mesures.e3 --output results/e3
```

E3 entraîne un MLP 64/64/10 avec SGD (lr 0,1 ; batch 16 ; graine 0), jusqu'à
loss train ≤ 0,01 ou 3000 époques. Cet entraînement autonome permet de contrôler
la mesure avant l'intégration du runner de Mathys. Il ne constitue pas la campagne E1.
La mesure utilise le train en float64 et K=20 bruits communs. Les facteurs par
neurone parcourent [1,1], [0,1;10] puis [0,01;100].

Sorties : `e3.csv`, `config.json` (convergence, réglages, version de PyTorch,
commit et présence de modifications locales) et `e3.png`. La fonction vérifie
l'égalité des logits et l'invariance élémentaire à 1e-10 près. Le ratio du mode
tenseur dépend des poids et facteurs : le ×11,7 de Saad n'est pas une constante.
Les sorties dans `results/` sont des vérifications locales ignorées par Git.
Les résultats finaux devront être régénérés depuis le code intégré et versionné,
puis placés dans `resultats/` et `figures/` pour être commités, selon l'issue.

Vérification locale du 29/11 : seuil atteint en 97 époques (loss 0,0097002).
La mesure élémentaire vaut 0,0013389132 pour les trois réparamétrisations
(ratios 1 à l'arrondi près). La mesure par tenseur est multipliée par environ
181 puis 233293. L'écart maximal entre logits est inférieur à 9e-15.
Ces facteurs extrêmes illustrent une dépendance aux coordonnées, pas une
dégradation des prédictions. Les quatre tests automatisés passent, y compris
la restauration après exception. Il s'agit d'un contrôle local sur une graine,
pas de résultats sur H1 ou H2.

## Points à préciser avant validation collective

1. Un IC 95 % contenant zéro donne une association **non établie**, pas une
   réfutation de H1. Un IC entièrement positif va à l'encontre du signe prévu.
   Des associations conditionnelles non significatives ne prouvent pas non plus
   que l'association globale vient exclusivement des hyperparamètres.
2. `loss ≤ eps` donne un seuil commun, pas une égalité exacte ni un certificat
   de minimum. Enregistrer la loss finale et examiner les dépassements du seuil ;
   publier aussi les échecs par couple (lr, batch), sans les masquer.
3. Utiliser Kendall tau-b pour gérer les ex aequo d'accuracy
   ([définition SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kendalltau.html)).
   Fixer le calcul des tau conditionnels avant la campagne. Le bootstrap doit
   tenir compte des graines appariées entre configurations ; seulement cinq
   graines rendent les intervalles fragiles. Un test fixe ne quantifie pas
   l'incertitude due à un nouveau tirage de données.
4. Fixer un modèle de référence et les sévérités des shifts sur validation,
   puis appliquer exactement les mêmes transformations à tous les modèles test.
   Une image corrompue n'est pas automatiquement un covariate shift strict
   préservant p(y|x) ; vérifier sa lisibilité.
5. Les baselines sont des comparaisons descriptives tant qu'aucune procédure
   d'évaluation de l'apport prédictif supplémentaire n'est fixée. Ne pas conclure
   « aucun apport » d'une simple égalité de corrélations marginales.

D'après l'issue et le message de Saad, l'échéance est le **8 décembre à 12 h**,
avec `Executive_Summary.pdf` de deux pages maximum dans `main`. Le sujet officiel
n'est pas fourni ici pour confirmer cette consigne indépendamment. Aucun rapport
long ni campagne CNN/ViT/PACS n'est entrepris dans cette contribution.

## Suite de la contribution Sami (1er décembre)

La mesure et E3 sont vérifiés. L'analyse E1 est prête pour le CSV du runner
de Mathys ; aucun résultat E1 n'est encore disponible sur les branches récupérées.
Le CSV du prototype à nombre d'époques fixé ne remplace pas cette campagne.

### Analyse E1

```bash
python -m unittest mesures.test_platitude mesures.test_analyse_e1 -v
python -m mesures.analyse_e1 --input resultats/e1_runs.csv --output results/analyse_e1
```

Le contrat CSV proposé au runner est **une ligne par (seed, lr, batch_size)** :

| Colonne | Contenu |
| --- | --- |
| `seed`, `lr`, `batch_size` | Graine d'entraînement, pas SGD et taille de batch |
| `train_loss`, `test_accuracy` | Loss finale et accuracy test entre 0 et 1 |
| `sharpness` | Mesure élémentaire sur train, r=0,05, K=20 |
| `weight_norm` | Norme L2 de l'ensemble des poids et biais concaténés |
| `updates` | Nombre effectif de pas d'optimisation |
| `converged` | `true` ou `false`, cohérent avec loss ≤ eps |
| `commit` | Hash du code ayant produit le run |

Pour un échec de convergence, `sharpness` et `weight_norm` peuvent rester vides.
Les échecs restent dans les effectifs par configuration. Un doublon, une accuracy
en pourcentage ou une convergence incohérente provoquent une erreur explicite.
Le runner n'étant pas encore publié, ce schéma est à raccorder à ses noms de colonnes.

Sorties : `e1_statistics.json` et `e1.png`. Le JSON conserve le SHA-256 du CSV,
les commits producteurs, les graines et les réglages de l'analyse.
Les statistiques portent sur les seuls runs convergés, sans masquer les échecs.
Les coefficients sont des [Kendall tau-b](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kendalltau.html),
globalement puis séparément à chaque lr et à chaque batch fixés. Il ne s'agit pas
d'un coefficient de corrélation partielle ou d'un contrôle causal.

Le bootstrap rééchantillonne les **graines entières**, en conservant toutes leurs
configurations disponibles (2000 tirages, graine d'analyse 0). Les IC percentile
à 95 % restent exploratoires avec cinq graines ; ils ne couvrent pas le tirage
d'un nouveau jeu de données. Le nombre de tirages non dégénérés est enregistré ;
aucun IC n'est affiché s'il y a moins de deux graines ou moins de 95 % de tirages
valides. Un tau indéfini (variable constante, groupe trop petit) est noté `null`.
Les IC multiples ne sont pas corrigés et ne doivent pas servir à sélectionner
après coup les seuls sous-groupes favorables.

La norme des poids, lr/batch et le nombre de mises à jour sont comparés
descriptivement. L'égalité de leurs corrélations ne démontre pas l'absence
d'apport supplémentaire de la sharpness. Un IC de H1 contenant zéro signifie
« association non établie ». Les résultats synthétiques des tests servent
uniquement à valider le code, jamais à étayer H1.

### Vérification du travail de Mathys

Les commits `ef599f0` et `47f009f`, déjà dans `sami`, contiennent
`theorie/mathys_utils.py` et `theorie/Mathys_step1.ipynb` : quadratique 2D,
gradient, Hessienne, sensibilité directionnelle et boîte de platitude.
L'exemple 1D de Sami correspond aux coupes sur les deux axes de sa quadratique.
On peut donc présenter une seule progression 1D → 2D → réseau, sans refaire
ses figures. Attention : les limites verticales de `plot_loss_surface` sont
fixées à `2*lim` et tronquent la courbe raide pour les paramètres par défaut ;
ne pas interpréter la partie hors cadre comme une saturation de la perte.
Le notebook utilise Plotly, qui doit être installé séparément pour sa lecture
interactive. Ses cellules importent `mathys_utils` depuis le dossier `theorie`.
Les fonctions numériques ont été vérifiées indépendamment du rendu : valeurs
propres (0,2 ; 20), demi-côtés (3 ; 0,3) et loss de 1,8 au coin de la boîte.
Le notebook complet n'a pas été exécuté : Plotly est absent de l'environnement.

Au 1er décembre, la branche distante `mathys` pointe sur `5d4a803` ; aucun
`run.py` ou `modeles/entrainement.py` n'est publié dans les branches récupérées.
Les données de Saad (`origin/saad`, `4b794d1`) reprennent la même séparation
stratifiée que `experiment.load_data`. L'intégration devra appeler son
`load_splits` et le `train_until` commun, sans multiplier les implémentations.

### Texte pour la synthèse et fil de présentation de Sami

La platitude décrit la sensibilité de la perte à une perturbation des poids.
Une pente nulle ne suffit pas à distinguer un minimum plat d'un minimum pointu :
sur une quadratique, la hausse de perte vaut exactement la moitié de la forme
quadratique définie par la Hessienne. L'exemple 2D de Mathys montre aussi qu'un
même minimum peut être plat dans une direction et pointu dans une autre.

Sur notre MLP ReLU, nous estimons une hausse de perte symétrisée sous bruit
gaussien proportionnel à la valeur absolue de chaque poids. Une remise à
l'échelle positive de chaque neurone, compensée dans la couche suivante,
préserve la fonction calculée. Avec les mêmes bruits, la mesure élémentaire
est elle aussi préservée, contrairement à la normalisation par tenseur.
E3 confirme ce contrôle numérique ; il ne teste pas la généralisation.

Le contrôle local reproduit le 1er décembre atteint une loss de 0,0097002 en
97 époques. La mesure élémentaire reste à 0,0013389132, tandis que la mesure
par tenseur est multipliée par environ 181 puis 233293. L'écart maximal des
logits reste inférieur à 9e-15. Les données de cette vérification sont dans
`resultats/sami_e3/` et la figure dans `figures/sami_e3.png`. Leur `config.json`
identifie le commit exécuté, alors propre : `17742e0`. Ce contrôle autonome
sur une graine devra être distingué des résultats de la campagne intégrée.

L'invariance étudiée ne couvre pas toutes les réparamétrisations. Les poids
nuls ne sont jamais perturbés, r est un écart-type relatif et non une borne,
et un seuil de loss ne certifie pas un minimum. La campagne E1 permettra
d'étudier une association entre sharpness et accuracy, sans établir de causalité.
**Conclusion E1 à compléter uniquement après réception des résultats réels.**

Pour environ quatre minutes à l'oral : 45 secondes sur pente/courbure en lien
avec Mathys, 60 secondes sur la mesure et son invariance, 60 secondes sur E3,
puis 75 secondes sur E1 (quand disponible) et les limites. La relecture par
le groupe, la campagne commune et la synthèse finale restent des étapes collectives.
