# Partie de Sami — environ 4 minutes

[Slides PDF](slides_sami.pdf) · [Notes d'oral](notes_sami.pdf)

Cinq slides : mesure relative, contrôle E3, protocole commun, association globale
E1 et contrôle à hyperparamètres fixés. Le gabarit reprend celui de Mathys
(`origin/mathys`, commit `423d6c0`) : format 4:3, bandeau gris, accents framboise,
mêmes polices, marges et pied de page. Cette partie s'insère après Mathys,
sans nouvelle page de titre, et se termine par une transition vers Saad.

## Modifier et compiler

Le contenu et les notes sont dans [contenu_sami.tex](contenu_sami.tex).
Le thème et le document principal sont dans [slides_sami.tex](slides_sami.tex).
Les deux figures vectorielles sont fournies dans `figures/`.

Depuis la racine du dépôt, avec Tectonic installé :

```bash
python slides/sami/generer_figures.py
tectonic slides/sami/slides_sami.tex --outdir slides/sami
tectonic slides/sami/notes_sami.tex --outdir slides/sami
```

Le script ne réentraîne aucun modèle ; il lit les CSV/JSON de `resultats/mnist/`.
Pour Overleaf, importer le contenu de ce dossier et choisir `slides_sami.tex`
comme document principal. Compiler `notes_sami.tex` produit les notes seules.

Pour fusionner avec les slides de Mathys, reprendre les cinq frames de
`contenu_sami.tex`, charger `tikz` et ajouter le dossier des deux figures au
`graphicspath` du document collectif. La numérotation suivra celle du groupe.

## Durées indicatives

| Slide | Temps |
|---|---:|
| Mesurer la sensibilité des poids | 45 s |
| E3 : même fonction, autres coordonnées | 45 s |
| Protocole commun | 35 s |
| E1 : association globale | 50 s |
| E1 : contrôle des hyperparamètres | 65 s |

Les remarques « si question » dans les notes sont des réserves pour les échanges,
pas du texte à réciter pendant ces quatre minutes.
