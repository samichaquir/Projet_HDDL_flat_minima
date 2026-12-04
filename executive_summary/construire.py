"""Prépare les chiffres et la figure du résumé ; ne relance aucun entraînement.

Depuis la racine : python executive_summary/construire.py
Puis : tectonic executive_summary/Executive_Summary.tex --outdir .
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def main():
    with (ROOT / 'resultats/mnist/campagne_sami/e1_runs.csv').open() as f:
        runs = list(csv.DictReader(f))
    with (ROOT / 'resultats/mnist/e2/e2_runs.csv').open() as f:
        shifts = list(csv.DictReader(f))
    assert len(runs) == 60 and len(shifts) == 540
    means = {}
    for row in runs:
        group = [s for s in shifts if s['checkpoint'] == row['checkpoint']]
        assert len(group) == 9
        means[row['checkpoint']] = sum(float(s['accuracy_drop']) for s in group) / 9

    e1 = read_json('resultats/mnist/analyse_e1/e1_statistics.json')
    controls = read_json('resultats/mnist/analyse_e1/controls.json')
    e2 = read_json('resultats/mnist/e2/e2_statistics.json')['primary']['accuracy_drop']
    global_e1 = next(a for a in e1['associations'] if a['group'] == 'global' and a['predictor'] == 'sharpness')
    def num(x):
        return f'{x:.3f}'.replace('.', '{,}')
    def ci(x):
        return '[' + num(x[0]) + ';' + num(x[1]) + ']'
    values = {
        'TauEUn': num(global_e1['tau']), 'ICEUn': ci(global_e1['ci95']),
        'TauEUnFixe': num(controls['stratified_tau']), 'ICEUnFixe': ci(controls['stratified_ci95']),
        'TauEDeux': num(e2['global_tau']['tau']), 'ICEDeux': ci(e2['global_tau']['ci95']),
        'TauEDeuxFixe': num(e2['stratified']['stratified_tau']),
        'ICEDeuxFixe': ci(e2['stratified']['stratified_ci95']),
    }
    (OUT / 'chiffres.tex').write_text('\n'.join('\\newcommand{\\'+k+'}{'+v+'}' for k,v in values.items())+'\n', encoding='utf-8')
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.1), layout='constrained')
    colors = {16:'#16647d', 64:'#ca7932', 256:'#9a487c'}
    for batch,color in colors.items():
        group = [r for r in runs if int(r['batch_size']) == batch]
        x = [float(r['sharpness'])*1000 for r in group]
        axes[0].scatter(x,[100*float(r['test_accuracy']) for r in group],s=22,color=color,alpha=.8,label=f'B = {batch}')
        axes[1].scatter(x,[100*means[r['checkpoint']] for r in group],s=22,color=color,alpha=.8,label=f'B = {batch}')
    axes[0].set(title='E1 · Performance sur le test propre',ylabel='Accuracy test (%)')
    axes[1].set(title='E2 · Dégradation sous les neuf conditions',ylabel="Baisse moyenne d'accuracy (points)")
    for ax in axes:
        ax.set_xlabel('Sharpness élémentaire × 1 000')
        ax.grid(alpha=.18)
    axes[0].legend(loc='lower left',fontsize=8)
    (OUT/'figures').mkdir(exist_ok=True)
    fig.savefig(OUT/'figures/synthese.png',dpi=220)
    plt.close(fig)
    print('Chiffres et figure extraits des 60 modèles MNIST.')


if __name__ == '__main__':
    main()
