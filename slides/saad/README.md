# Partie de Saad — environ 4 minutes

[Slides PDF](slides_saad.pdf) · [Notes d'oral](notes_saad.pdf)

Quatre slides principales et cinq annexes : neuf conditions de shift calibrées
sur la validation, résultat global d'E2, paradoxe de Simpson à $(\eta, B)$ fixés,
puis conclusion et limites de l'ensemble du projet (suivies de cinq annexes pour
les questions du jury). Le gabarit reprend le préambule commun de Mathys : format
4:3, bandeau gris, accents framboise, mêmes polices, marges et pied de page. Cette
partie s'insère après celle de Sami, en dernier, sans nouvelle page de titre, et
clôt la présentation collective.

## Modifier et compiler

Le contenu et les notes sont dans [contenu_saad.tex](contenu_saad.tex).
Le thème et le document principal sont dans [slides_saad.tex](slides_saad.tex).
Les quatre figures vectorielles sont dans `figures/`.

Pour régénérer les figures (depuis la racine du dépôt) :

```bash
python slides/saad/generer_figures.py
```

Le script ne réentraîne aucun modèle ; il lit `resultats/mnist/e2/e2_runs.csv` et
`resultats/mnist/e2/e2_statistics.json`, génère `simpson_e2_A.pdf` et
`simpson_e2.pdf`, et copie `figures/shifts_grille.pdf` et `figures/e2_tau.pdf`
dans `slides/saad/figures/`.

Pour compiler les slides et les notes avec `pdflatex` (TinyTeX, deux passes,
depuis `slides/saad/`) :

```bash
cd slides/saad
pdflatex -interaction=nonstopmode slides_saad.tex
pdflatex -interaction=nonstopmode slides_saad.tex
pdflatex -interaction=nonstopmode notes_saad.tex
pdflatex -interaction=nonstopmode notes_saad.tex
```

Pour fusionner dans le document collectif, reprendre les frames de
`contenu_saad.tex` à la suite de celles de Sami ; ajouter `slides/saad/figures/`
au `\graphicspath` du document collectif. La numérotation suivra celle du groupe.

## Durées indicatives

| Slide | Temps |
|---|---:|
| Neuf conditions de shift calibrées sur la validation | 55 s |
| E2 : globalement, les minima plats perdent moins | 55 s |
| Paradoxe de Simpson : l'association s'inverse à $(\eta, B)$ fixés | 65 s |
| Conclusion : aucun effet propre établi au-delà de $(\eta, B)$ | 60 s |

Les cinq annexes et les remarques « Si question » dans les notes sont des réserves
pour les échanges avec le jury, pas du texte à réciter pendant ces quatre minutes.
