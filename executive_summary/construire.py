"""Prépare les chiffres et la figure du résumé ; ne relance aucun entraînement.

Depuis la racine : python executive_summary/construire.py
Puis (pdflatex) : cd executive_summary && pdflatex Executive_Summary.tex (×2) && mv Executive_Summary.pdf ..
Ou (Tectonic)  : tectonic executive_summary/Executive_Summary.tex --outdir .
"""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def fmt_fr(value, decimals):
    return f'{value:.{decimals}f}'.replace('.', '{,}')


def fmt_int_fr(value):
    return f'{int(value):,}'.replace(',', r'\,')


def fmt_thousands_fr(value, decimals):
    whole, frac = f'{value:,.{decimals}f}'.split('.')
    return whole.replace(',', r'\,') + '{,}' + frac


def fmt_sci_fr(value, decimals=2):
    exp = int(math.floor(math.log10(abs(value))))
    mant = value / (10 ** exp)
    return f'{mant:.{decimals}f}'.replace('.', '{,}') + rf'\times 10^{{{exp}}}'


def make_figure(runs, means, tau_e1, tau_e1_strat, tau_e2, tau_e2_strat):
    plt.rcParams.update({
        'font.size': 8.5,
        'axes.titlesize': 9.0,
        'axes.labelsize': 8.5,
        'xtick.labelsize': 8.0,
        'ytick.labelsize': 8.0,
        'legend.fontsize': 8.0,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })

    fig, axes = plt.subplots(
        1, 2, figsize=(7.05, 2.32), constrained_layout=True
    )

    ratios = [float(r['lr']) / int(r['batch_size']) for r in runs]
    norm = LogNorm(vmin=min(ratios), vmax=max(ratios))
    cmap = plt.get_cmap('viridis')

    markers = {16: 'o', 64: 's', 256: '^'}
    sc = None
    for batch, marker in markers.items():
        group = [r for r in runs if int(r['batch_size']) == batch]
        x = [float(r['sharpness']) * 1000.0 for r in group]
        y1 = [100.0 * float(r['test_accuracy']) for r in group]
        y2 = [100.0 * means[r['checkpoint']] for r in group]
        c = [float(r['lr']) / int(r['batch_size']) for r in group]
        sc = axes[0].scatter(
            x, y1, c=c, cmap=cmap, norm=norm, marker=marker,
            s=28, alpha=0.92, edgecolors='#222222', linewidths=0.35, zorder=3
        )
        axes[1].scatter(
            x, y2, c=c, cmap=cmap, norm=norm, marker=marker,
            s=28, alpha=0.92, edgecolors='#222222', linewidths=0.35, zorder=3
        )

    axes[0].set_title('E1 · Test propre', pad=5)
    axes[0].set_ylabel('Accuracy test (%)')
    axes[1].set_title('E2 · Neuf conditions de shift', pad=5)
    axes[1].set_ylabel("Baisse moyenne (points)")

    fmt_x = FuncFormatter(lambda v, _: f'{v:.1f}'.replace('.', ','))
    fmt_y1 = FuncFormatter(lambda v, _: f'{v:.1f}'.replace('.', ','))
    fmt_y2 = FuncFormatter(lambda v, _: f'{int(round(v))}')
    axes[0].set_ylim(97.27, 97.83)
    axes[0].yaxis.set_major_locator(MultipleLocator(0.1))
    axes[0].yaxis.set_major_formatter(fmt_y1)
    axes[1].set_ylim(11.3, 26.9)
    axes[1].yaxis.set_major_locator(MultipleLocator(2))
    axes[1].yaxis.set_major_formatter(fmt_y2)

    for ax in axes:
        ax.set_xlabel(r'Sharpness élémentaire $\widehat{S}_r\;(\times 10^{-3})$')
        ax.xaxis.set_major_locator(MultipleLocator(0.5))
        ax.xaxis.set_major_formatter(fmt_x)
        ax.grid(alpha=0.20, linewidth=0.5, zorder=0)

    # Légende discrète des formes (taille de batch B) dans E2 en bas à droite (zone vide)
    handles = [
        Line2D([0], [0], marker=m, color='none', markerfacecolor='#555555',
               markeredgecolor='#222222', markeredgewidth=0.35,
               markersize=5.0, label=f'B = {b}')
        for b, m in markers.items()
    ]
    axes[1].legend(
        handles=handles, loc='lower right', frameon=True,
        framealpha=0.92, edgecolor='#cccccc', handletextpad=0.3,
        borderpad=0.32, labelspacing=0.22
    )

    # Annotations discrètes τ global vs τ stratifié
    box_style = dict(
        boxstyle='round,pad=0.28', facecolor='white',
        edgecolor='#cccccc', alpha=0.92, linewidth=0.6
    )

    def fmt_tau_txt(v, plus=False):
        s = f'{v:+.3f}' if plus else f'{v:.3f}'
        return s.replace('-', '−').replace('.', ',')

    txt_e1 = (
        f"Global $\\tau_b$ = {fmt_tau_txt(tau_e1)}\n"
        f"Strat. $\\tau$ = {fmt_tau_txt(tau_e1_strat)}"
    )
    txt_e2 = (
        f"Global $\\tau_b$ = {fmt_tau_txt(tau_e2, plus=True)}\n"
        f"Strat. $\\tau$ = {fmt_tau_txt(tau_e2_strat)}"
    )
    axes[0].text(
        0.97, 0.96, txt_e1, transform=axes[0].transAxes,
        ha='right', va='top', fontsize=8.0, bbox=box_style, zorder=4
    )
    axes[1].text(
        0.03, 0.96, txt_e2, transform=axes[1].transAxes,
        ha='left', va='top', fontsize=8.0, bbox=box_style, zorder=4
    )

    cbar = fig.colorbar(sc, ax=axes, pad=0.02, aspect=22, shrink=0.95)
    cbar.set_label(r'Régime $\eta / B$ (éch. $\log_{10}$)', fontsize=8.0)
    cbar.ax.tick_params(labelsize=8.0)

    (OUT / 'figures').mkdir(exist_ok=True)
    fig.savefig(OUT / 'figures/synthese.png', dpi=300)
    plt.close(fig)


def main():
    with (ROOT / 'resultats/mnist/campagne_sami/e1_runs.csv').open(encoding='utf-8') as f:
        runs = list(csv.DictReader(f))
    with (ROOT / 'resultats/mnist/e2/e2_runs.csv').open(encoding='utf-8') as f:
        shifts = list(csv.DictReader(f))
    with (ROOT / 'resultats/mnist/e3/e3.csv').open(encoding='utf-8') as f:
        e3_rows = list(csv.DictReader(f))
    assert len(runs) == 60 and len(shifts) == 540

    means = {}
    for row in runs:
        group = [s for s in shifts if s['checkpoint'] == row['checkpoint']]
        assert len(group) == 9
        means[row['checkpoint']] = sum(float(s['accuracy_drop']) for s in group) / 9

    e1 = read_json('resultats/mnist/analyse_e1/e1_statistics.json')
    controls = read_json('resultats/mnist/analyse_e1/controls.json')
    e2_full = read_json('resultats/mnist/e2/e2_statistics.json')
    e2 = e2_full['primary']['accuracy_drop']
    e2_verif = read_json('resultats/mnist/e2/verification.json')
    e3_cfg = read_json('resultats/mnist/e3/config.json')

    def find_assoc(assocs, group, predictor):
        return next(a for a in assocs if a['group'] == group and a['predictor'] == predictor)

    global_e1 = find_assoc(e1['associations'], 'global', 'sharpness')
    e1_eta_b = find_assoc(e1['associations'], 'global', 'lr_over_batch')
    e1_norme = find_assoc(e1['associations'], 'global', 'weight_norm')
    e1_b64 = find_assoc(e1['associations'], 'batch_size=64', 'sharpness')

    e2_assocs = e2_full['mean_9_conditions']['accuracy_drop']['associations']
    e2_eta_b = find_assoc(e2_assocs, 'global', 'lr_over_batch')
    e2_norme = find_assoc(e2_assocs, 'global', 'weight_norm')
    e2_trans_s1 = next(
        c for c in e2_full['conditions']
        if c['kind'] == 'translation' and c['severity'] == 1
    )['accuracy_drop']['stratified']

    pc = controls['predictive_comparison']
    ridge_gain_pct = 100.0 * (pc['with_sharpness_mse'] - pc['baseline_mse']) / pc['baseline_mse']
    ridge_folds_pos = sum(1 for fld in pc['folds'] if fld['mse_gain'] > 0)

    losses = [float(r['train_loss']) for r in runs]
    accs = [100.0 * float(r['test_accuracy']) for r in runs]

    def e3_row(span, mode):
        return next(r for r in e3_rows if int(r['span']) == span and r['mode'] == mode)

    e3_ref = e3_row(0, 'element')
    e3_e1 = e3_row(1, 'element')
    e3_e2 = e3_row(2, 'element')
    e3_t1 = e3_row(1, 'tenseur')
    e3_t2 = e3_row(2, 'tenseur')
    e3_max_logit = max(float(r['max_logit_error']) for r in e3_rows)

    def num(x):
        return f'{x:.3f}'.replace('.', '{,}')

    def ci(x):
        return '[' + num(x[0]) + ';' + num(x[1]) + ']'

    # Les 8 premières macros conservent strictement leurs noms et valeurs existants.
    values = {
        'TauEUn': num(global_e1['tau']),
        'ICEUn': ci(global_e1['ci95']),
        'TauEUnFixe': num(controls['stratified_tau']),
        'ICEUnFixe': ci(controls['stratified_ci95']),
        'TauEDeux': num(e2['global_tau']['tau']),
        'ICEDeux': ci(e2['global_tau']['ci95']),
        'TauEDeuxFixe': num(e2['stratified']['stratified_tau']),
        'ICEDeuxFixe': ci(e2['stratified']['stratified_ci95']),
        # Macros complémentaires de traçabilité (campagne, E1, E2, E3, tests)
        'NbModeles': str(e1['total']),
        'NbConverges': str(e1['converged']),
        'LossMin': fmt_fr(min(losses), 5),
        'LossMax': fmt_fr(max(losses), 5),
        'AccMin': fmt_fr(min(accs), 2),
        'AccMax': fmt_fr(max(accs), 2),
        'TauEUnEtaB': num(e1_eta_b['tau']),
        'TauEUnNorme': num(e1_norme['tau']),
        'TauEUnBSoixanteQuatre': num(e1_b64['tau']),
        'ICEUnBSoixanteQuatre': ci(e1_b64['ci95']),
        'RidgeBaseMSE': fmt_sci_fr(pc['baseline_mse'], 3),
        'RidgeSharpMSE': fmt_sci_fr(pc['with_sharpness_mse'], 3),
        'RidgeGainPct': fmt_fr(ridge_gain_pct, 1),
        'RidgeFoldsPos': str(ridge_folds_pos),
        'EDeuxLignes': fmt_int_fr(e2_verif['csv_checks']['e2_runs.csv']['rows']),
        'EDeuxEvals': fmt_int_fr(e2_verif['csv_checks']['e2_draws.csv']['rows']),
        'EDeuxPlat': fmt_fr(100.0 * e2['effect_size']['flattest_third_mean_drop'], 2),
        'EDeuxPointu': fmt_fr(100.0 * e2['effect_size']['sharpest_third_mean_drop'], 2),
        'TauEDeuxEtaB': num(e2_eta_b['tau']),
        'TauEDeuxNorme': num(e2_norme['tau']),
        'TauEDeuxTransSUnFixe': num(e2_trans_s1['stratified_tau']),
        'ICEDeuxTransSUnFixe': ci(e2_trans_s1['stratified_ci95']),
        'ETroisLoss': fmt_fr(e3_cfg['train_loss'], 6),
        'ETroisEpoques': str(e3_cfg['epochs']),
        'ETroisSharpElem': fmt_fr(float(e3_ref['sharpness']), 8),
        'ETroisMaxLogit': fmt_sci_fr(e3_max_logit, 2),
        'ETroisRatioElemUn': fmt_fr(float(e3_e1['ratio']), 3),
        'ETroisRatioElemDeux': fmt_fr(float(e3_e2['ratio']), 3),
        'ETroisRatioTensUn': fmt_thousands_fr(float(e3_t1['ratio']), 2),
        'ETroisRatioTensDeux': fmt_thousands_fr(float(e3_t2['ratio']), 2),
        'NbTests': str(e2_verif['tests_passed']),
    }
    (OUT / 'chiffres.tex').write_text(
        '\n'.join('\\newcommand{\\' + k + '}{' + v + '}' for k, v in values.items()) + '\n',
        encoding='utf-8',
    )

    make_figure(
        runs, means,
        global_e1['tau'], controls['stratified_tau'],
        e2['global_tau']['tau'], e2['stratified']['stratified_tau'],
    )
    print('Chiffres et figure extraits des 60 modèles MNIST.')


if __name__ == '__main__':
    main()
