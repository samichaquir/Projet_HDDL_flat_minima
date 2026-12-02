# Minima plats et pointus en une dimension

Contribution de Sami à l'[issue #1](https://github.com/samichaquir/Projet_HDDL_flat_minima/issues/1).

## Deux pertes de même minimum

On considère un paramètre réel θ et deux pertes synthétiques :

\[
L_{\mathrm{plat}}(\theta)=0{,}1\theta^2,
\qquad L_{\mathrm{pointu}}(\theta)=10\theta^2.
\]

Elles sont positives et atteignent toutes deux leur minimum global en θ = 0,
avec une perte nulle. On compare leur forme dans les mêmes coordonnées et
avec les mêmes échelles sur les axes.

![Pertes quadratiques, pentes et courbures](figures/minima_1d.png)

La courbe bleue monte lentement autour du minimum ; la courbe orange monte
beaucoup plus vite. Le panneau central montre pourtant que leurs pentes
s'annulent toutes deux au minimum. Le panneau de droite permet de les distinguer.

## Dérivées : pente et courbure

Pour L(θ) = aθ², on obtient L′(θ) = 2aθ et L″(θ) = 2a.

| Quantité | Minimum plat | Minimum pointu |
| --- | --- | --- |
| Perte L(θ) | 0,1θ² | 10θ² |
| Pente L′(θ) | 0,2θ | 20θ |
| Pente au minimum L′(0) | 0 | 0 |
| Courbure L″(θ) | 0,2 | 20 |

La **pente** décrit la variation au premier ordre de la perte lorsqu'on change
le paramètre. Son signe indique si la perte augmente ou diminue quand θ augmente.
Une pente nulle caractérise ici un point stationnaire, mais ne dit pas si le
minimum est plat ou pointu. En général, elle ne suffit même pas à identifier
un minimum : un maximum peut aussi avoir une pente nulle.

La **courbure**, au sens de la dérivée seconde utilisée en optimisation, décrit
la variation de la pente. Ici, les deux dérivées secondes sont strictement
positives : les deux fonctions sont strictement convexes. La courbure de la
perte pointue est 100 fois celle de la perte plate. En une dimension, la
Hessienne se réduit à cette dérivée seconde.

## Sensibilité à une perturbation

Pour une petite perturbation δ autour d'un point θ, le développement de Taylor donne :

\[
L(\theta+\delta)\simeq L(\theta)+L'(\theta)\delta
+\tfrac12 L''(\theta)\delta^2.
\]

Pour nos quadratiques, cette égalité est exacte pour toute valeur de δ.
Au minimum, le terme de pente disparaît et la hausse de perte est donc :

\[
\Delta L_{\mathrm{plat}}=0{,}1\delta^2,
\qquad \Delta L_{\mathrm{pointu}}=10\delta^2.
\]

| Perturbation absolue \|δ\| | Hausse de perte plate | Hausse de perte pointue |
| --- | --- | --- |
| 0,1 | 0,001 | 0,1 |
| 0,5 | 0,025 | 2,5 |
| 1 | 0,1 | 10 |

À perturbation identique et non nulle, la hausse de perte est 100 fois plus
grande pour le minimum pointu. On peut aussi fixer une hausse tolérée ε > 0 :
la région où L(θ) ≤ ε a pour largeur 2√(ε/a). Elle est donc 10 fois plus
large pour la perte plate. Par exemple, pour ε = 0,1, les intervalles sont
[−1 ; 1] et [−0,1 ; 0,1].

## Ce que l'exemple permet de conclure

Ces fonctions illustrent la sensibilité locale à une perturbation du paramètre.
Elles ne contiennent ni données d'entraînement ni données de test : elles ne
démontrent donc pas qu'un minimum plat généralise mieux.

La comparaison dépend aussi des coordonnées. Si on remplace θ par u/c, avec
c > 0, alors L(u) = (a/c²)u² : sa dérivée seconde devient 2a/c².
Une courbure brute doit donc être interprétée avec une échelle de paramètres
fixée. Les problèmes de réparamétrisation des réseaux sont discutés par
[Dinh et al. (2017)](https://arxiv.org/abs/1703.04933) et dans la
[bibliographie du projet](bibliographie.md).

Dans cet exemple, les perturbations sont **absolues**. Une perturbation
proportionnelle à |θ| serait nulle au minimum θ = 0 et ne permettrait pas
de comparer les deux pertes.

## Reproduction et relecture

Depuis la racine du dépôt, avec les dépendances de `requirements.txt` installées :

```bash
python theorie/minima_1d.py
```

Le script déterministe utilise NumPy et Matplotlib, sans entraînement ni
téléchargement. Il produit `theorie/figures/minima_1d.png` et une version
vectorielle `theorie/figures/minima_1d.pdf`. On peut choisir un autre dossier
avec `--output results/theorie`. Les fichiers de même nom sont remplacés.

Pour le point de fin d'étape : montrer d'abord que les deux pentes sont nulles
au minimum, puis comparer les courbures et les hausses de perte pour δ = 0,1.
La relecture par un autre membre du groupe et la présentation restent à faire,
conformément à l'issue #1.
