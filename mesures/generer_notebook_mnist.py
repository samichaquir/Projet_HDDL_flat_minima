"""Générer le notebook de synthèse à partir des livrables MNIST versionnés."""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def main():
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    notebook = nbf.v4.new_notebook(cells=[
        md("""# Sami — Platitude et généralisation sur MNIST

Contribution individuelle complète : théorie 1D, mesure élémentaire relative,
contrôle E3, **60 MLP effectivement entraînés**, analyse E1 et livraison pour E2.
Toutes les statistiques et figures de ce notebook sont issues de MNIST.
Les exemples quadratiques expliquent la notion ; ils ne sont pas un test de généralisation.
"""),
        code("""from pathlib import Path
import sys, csv, json
from IPython.display import display, Image
ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents)
            if (p / 'experiment.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BASE = ROOT / 'resultats/mnist'
stats = json.loads((BASE / 'analyse_e1/e1_statistics.json').read_text(encoding='utf-8'))
controls = json.loads((BASE / 'analyse_e1/controls.json').read_text(encoding='utf-8'))
verification = json.loads((BASE / 'campagne_sami/verification.json').read_text(encoding='utf-8'))
with (BASE / 'campagne_sami/e1_runs.csv').open(encoding='utf-8') as f:
    runs = list(csv.DictReader(f))
assert len(runs) == stats['total'] == verification['checkpoints_verified'] == 60
assert all(r['dataset'] == 'mnist' for r in runs)
print('60 checkpoints livrés et métriques reproduites.')
"""),
        md(r"""## 1. Théorie 1D et lien avec Mathys

$L_p(\theta)=0.1\theta^2$ et $L_r(\theta)=10\theta^2$ ont le même minimum et une pente
nulle en zéro, mais des courbures 0.2 et 20. Pour un déplacement absolu de 0.1,
les hausses valent 0.001 et 0.1. Une pente nulle ne signifie donc pas un minimum plat.
Ces courbes sont les coupes de $L(\theta_1,\theta_2)=0.1\theta_1^2+10\theta_2^2$ :
la Hessienne de Mathys est diagonale, de valeurs propres 0.2 et 20.
"""),
        code("display(Image(filename=str(ROOT / 'theorie/figures/minima_1d.png')))"),
        md(r"""## 2. Mesure et coupe de loss

$$\delta_k=r|w|\odot z_k,\qquad
\widehat S_r=\frac1K\sum_k\left[\frac{L(w+\delta_k)+L(w-\delta_k)}2-L(w)\right].$$

On utilise r=0.05, K=20, graine de mesure 0, sur toute la loss train, en float64.
La moyenne symétrisée annule le terme linéaire. Si la perte est localement lisse,
$E[S_r]\simeq r^2\mathrm{tr}(DHD)/2$, avec $D=\mathrm{diag}(|w|)$.
Les frontières ReLU limitent cette approximation. Le rayon est un écart-type, pas une borne.
Un poids nul reste nul. La mesure est une moyenne, pas le maximum dans une boule.

Les paramètres, buffers, modes et RNG sont préservés. La coupe garde une direction
fixe et ne certifie ni un minimum exact ni la platitude dans toutes les directions.
"""),
        code("display(Image(filename=str(BASE / 'campagne_sami/coupe_loss.png')))"),
        md(r"""## 3. E3 : fonction identique, coordonnées différentes

Pour une matrice diagonale positive C, remplacer $W_1,b_1,W_2$ par
$CW_1,Cb_1,W_2C^{-1}$ préserve les prédictions ReLU. Le bruit élémentaire relatif
respecte cette transformation avec des tirages appariés ; le bruit par tenseur
ne la respecte pas en général. L'invariance démontrée est limitée à cette famille.
Le contrôle utilise un MLP convergé, puis 20 tirages par condition sans réentraînement.
"""),
        code("""e3 = json.loads((BASE / 'e3/config.json').read_text())
print('Époques :', e3['epochs'], '| loss train :', e3['train_loss'], '| K :', e3['K'])
with (BASE / 'e3/e3.csv').open() as f:
    for row in csv.DictReader(f):
        print('q =', row['span'], row['mode'], 'ratio =', round(float(row['ratio']), 3),
              'erreur logits =', row['max_logit_error'])
display(Image(filename=str(BASE / 'e3/e3.png')))
"""),
        md("""## 4. Campagne E1 : protocole MNIST

50 000 images train / 10 000 validation, séparation stratifiée du train officiel
(graine 42), test officiel de 10 000 images intact. Pixels /255 ; MLP 784–64–10 ReLU.
SGD sans momentum, lr ∈ {0.02, 0.05, 0.1, 0.2}, batch ∈ {16, 64, 256}, cinq graines.
L'initialisation est commune aux configurations d'une même graine.
Arrêt en fin d'époque à loss train ≤ 0.01, plafond 3000 époques.
Le seuil ne donne pas des losses strictement égales ni le même nombre de mises à jour.
"""),
        code("""print('Convergés :', stats['converged'], '/', stats['total'])
print('Loss train min/max :', min(float(r['train_loss']) for r in runs), max(float(r['train_loss']) for r in runs))
print('Accuracy test min/max (%) :', 100*min(float(r['test_accuracy']) for r in runs), 100*max(float(r['test_accuracy']) for r in runs))
print('Échecs :', [r for r in stats['failures'] if r['failed']])
"""),
        md("""## 5. E1 : association et baselines

Kendall tau-b traite les ex æquo. Une association négative entre sharpness et accuracy
va dans le sens « moins sensible, meilleure accuracy ». Les IC sont exploratoires,
avec 2000 bootstrap par graines entières (seed 0), conservant les configurations appariées.
Ils ne couvrent pas de nouveaux tirages d'images. Les comparaisons multiples ne sont pas corrigées.
"""),
        code("""for row in stats['associations']:
    if row['group'] == 'global' or row['predictor'] == 'sharpness':
        print(row['group'], row['predictor'], 'tau =', round(row['tau'], 3) if row['tau'] is not None else None,
              'IC95 =', [round(v, 3) for v in row['ci95']] if row['ci95'] else None)
display(Image(filename=str(BASE / 'analyse_e1/e1.png')))
"""),
        md("""## 6. Au-delà des hyperparamètres ?

Un contrôle ne compare que les paires ayant simultanément le même lr et le même batch.
L'IC atteint zéro : l'association conditionnelle n'est pas établie.
La prédiction hors graine compare une Ridge alpha=1 sur log(lr), log(batch) et leur
interaction, puis ajoute la sharpness. La normalisation est ajustée uniquement
sur les graines d'apprentissage. Les folds partagent le même test d'images et sont dépendants.
Cette analyse reste exploratoire et ne démontre ni causalité ni supériorité générale.
"""),
        code("""print('Tau à lr ET batch fixés :', controls['stratified_tau'], controls['stratified_ci95'])
p = controls['predictive_comparison']
print('MSE baseline :', p['baseline_mse'], '| + sharpness :', p['with_sharpness_mse'])
print('Gain moyen relatif (%) :', 100*p['mse_gain']/p['baseline_mse'])
print('Graines avec gain :', sum(f['mse_gain'] > 0 for f in p['folds']), '/ 5')
"""),
        md("""## 7. Conclusion et limites

Sur les 60 MLP MNIST convergés, tau global = **−0.392**, IC **[−0.535, −0.268]** :
la moindre sensibilité relative est associée à une meilleure accuracy dans cette grille.
À lr et batch simultanément fixés, tau = −0.293 et l'IC [−0.708, 0] ne permet pas
d'établir l'association. L'ajout de la sharpness réduit l'erreur prédictive hors graine
d'environ 18.7 %, avec un gain sur quatre graines sur cinq ; ce résultat est exploratoire.

E3 confirme l'importance des coordonnées. Les cinq graines, le test fixe, le seuil de
loss et l'unique architecture limitent les conclusions. La robustesse aux poids
n'implique pas la robustesse aux images : c'est la question E2 de Saad.
"""),
        md("""## 8. Livraison à Saad et reproduction

Les 60 poids sont versionnés dans `resultats/mnist/campagne_sami/`, avec leurs SHA-256,
historiques et métriques vérifiées. Voir [donnees/README.md](../donnees/README.md#reproduire-e2).

```bash
python -m mesures.livraison_mnist --verify-only
python -m donnees.evaluation_e2
```

E2 utilise les mêmes images modifiées pour tous les modèles, cinq graines de shift,
trois shifts et trois sévérités. Les sévérités sont calibrées sur la validation MNIST,
sans adaptation sur le test. Un test d'intégration sur un modèle est livré séparément.
Saad a livré E2 complet dans `resultats/mnist/e2/` : tau global +0,542,
tau stratifié -0,367. Voir `donnees/README.md` pour les résultats et leurs limites.

Pour refaire E1/E3, les commandes complètes sont dans le [README](../README.md).
Le rapport LaTeX individuel reste local dans `rapports/`.

### Trame orale (4 minutes)
45 s : théorie 1D ; 45 s : mesure ; 60 s : E3 ; 90 s : résultats MNIST, contrôles et limites.
La synthèse collective est dans `Executive_Summary.pdf` (deux pages).
Sa relecture humaine et la répétition de l'oral restent des étapes du groupe.
"""),
    ])
    notebook.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    notebook.metadata["language_info"] = {"name": "python"}
    nbf.write(notebook, ROOT / "mesures/e1_e3_mnist.ipynb")


if __name__ == "__main__":
    main()
