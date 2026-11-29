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
