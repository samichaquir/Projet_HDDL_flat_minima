# Executive summary collectif

Le rendu est [Executive_Summary.pdf](../Executive_Summary.pdf), deux pages.
La synthèse couvre E1, E2 et E3 sur les mêmes 60 MLP MNIST. Le texte individuel
E2 de Saad reste dans `parties/`, avec les formulations statistiques corrigées.

Depuis la racine, avec les dépendances du projet et `pdflatex` (ou Tectonic) installé :

```bash
python executive_summary/construire.py
(cd executive_summary && pdflatex Executive_Summary.tex && pdflatex Executive_Summary.tex) && mv executive_summary/Executive_Summary.pdf .
# Ou avec Tectonic :
# tectonic executive_summary/Executive_Summary.tex --outdir .
```

Le script extrait les chiffres et la figure des CSV/JSON versionnés. Il ne lance
aucun entraînement. `chiffres.tex` et `figures/synthese.png` sont aussi fournis pour
compiler directement. Pour Overleaf, importer ce dossier et choisir
`Executive_Summary.tex` comme document principal.

Les études complémentaires de Mathys sont dans
[theorie/courbure_2d_hessienne.ipynb](../theorie/courbure_2d_hessienne.ipynb),
[modeles/complement_batch_a_mises_a_jour_fixees.ipynb](../modeles/complement_batch_a_mises_a_jour_fixees.ipynb),
[modeles/complement_mlp_cnn_shifts.ipynb](../modeles/complement_mlp_cnn_shifts.ipynb) et
[modeles/complement_convergence_cout.ipynb](../modeles/complement_convergence_cout.ipynb)
(synthèse dans [parties/complements_mathys.tex](parties/complements_mathys.tex)).
Leur protocole diffère de la campagne commune ; elles ne sont pas fusionnées
numériquement avec E1/E2. Le résumé ne revendique pas leur validation complète.

Avant le rendu annoncé le 8 décembre à midi : relecture du PDF par les trois
membres. Pour l'oral de 12 minutes : environ 4 minutes sur théorie/protocole
(Mathys), 4 sur mesure/E1/E3 (Sami), 4 sur E2 et conclusion (Saad). Les tests et
la compilation ne remplacent pas cette relecture ni la répétition.
