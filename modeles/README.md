# Modèles et études complémentaires

La campagne commune utilise le MLP `784 → 64 → 10` de `mlp.py`.
Ses 60 checkpoints et résultats E1/E2/E3 sont décrits dans le
[protocole](../PROTOCOLE.md) et le [guide des mesures](../mesures/README.md).

Les notebooks de Mathys apportent des contrôles complémentaires, avec un protocole
distinct : 10 000 images train MNIST, normalisation par moyenne/écart-type du train,
MLP `784 → 256 → 256 → 10` ou petit CNN. Leurs chiffres ne sont pas agrégés avec E1/E2.

| Notebook | Question et portée |
|---|---|
| [Batch à mises à jour fixées](complement_batch_a_mises_a_jour_fixees.ipynb) | Comparaison des coupes et de la Hessienne après 3 000 mises à jour ; le nombre d'époques dépend du batch. |
| [MLP/CNN et shifts](complement_mlp_cnn_shifts.ipynb) | 2 architectures × 2 batchs × 3 graines ; comparaison exploratoire des deux CNN extrêmes sous corruption. |
| [Convergence et coût](complement_convergence_cout.ipynb) | CNN, 5 batchs, une graine : 50 époques puis arrêt à loss train ≤ 0,03. À loss comparable, la courbure maximale croît avec le batch, mais la largeur de coupe n'est pas monotone. |

La [théorie 2D](../theorie/courbure_2d_hessienne.ipynb) introduit les notions de
gradient, Hessienne et sensibilité directionnelle.

## Lecture et exécution

Les sorties sont conservées pour lire les résultats sans relancer les entraînements.
Pour les figures Plotly interactives, ouvrir les notebooks dans un environnement
Jupyter ou VS Code ; l'aperçu GitHub peut ne pas afficher ces figures.

Installer `pip install -r requirements-notebooks.txt` depuis la racine, puis choisir
ce même environnement Python comme noyau. Les imports fonctionnent depuis la racine
ou le dossier du notebook. MNIST est téléchargé dans `data/` à la racine ; les caches
et poids générés par les compléments sont écrits dans `results/complements_mathys/`,
ignoré par Git. Les utilitaires s'importent sous la forme `from modeles import utils_mlp_cnn`.

Exécuter toutes les cellules des compléments relance des entraînements potentiellement
longs. L'étape MLP/CNN peut relire les coupes déjà enregistrées avec
`charge_resultats_notebook()` ; cela ne reconstitue pas les poids. Les fonctions de
chargement des modèles peuvent réentraîner un modèle si son cache est absent.

## Limites de la vérification

Les imports, les shifts sur un petit tenseur et la lecture des 12 résultats MLP/CNN
sont vérifiés par `python scripts/verifier_depot.py`. Les entraînements longs de ces
compléments ne sont pas exécutés par la CI. Les bilans convergence/coût sont tirés
des sorties enregistrées par Mathys. Les temps de A et B ne permettent pas une
comparaison contrôlée entre les deux exécutions : leur coût par mise à jour diffère
fortement, sans information suffisante pour en déterminer la cause.
