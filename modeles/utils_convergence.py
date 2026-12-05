import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from torchvision import datasets
from IPython.display import Markdown, display

# fonctions des étapes 2 et 3 réutilisées telles quelles
from .utils_batch import evaluate, get_params, set_params, hessian_lambda_max
from .utils_mlp_cnn import make_model, random_direction, loss_alpha, _intervalle_tolerable, OUTPUT


COUL_TRAIN = "#5b4bc4"
COUL_VAL = "#2a9d8f"
COUL_TEST = "#e8743b"
# une couleur par taille de batch, de la plus petite (foncé) à la plus grande (clair)
COUL_B = ["#0d0887", "#6a00a8", "#b12a90", "#e16462", "#f89540", "#c9a400"]


def _coul(i):
    return COUL_B[i % len(COUL_B)]


def _fmt_B(B):
    return f"{B:,}".replace(",", " ")


# =====================================================================
# 1. Données : train et test de l'étape 3, plus un jeu de validation
# =====================================================================

def load_validation(n_train=10000, n_val=5000, root="./data", seed=0):
    """Jeu de validation : n_val images tirées parmi les 50 000 images d'entraînement
    officielles que load_mnist(n_train, seed) n'a PAS gardées (même tirage randperm),
    normalisées avec la moyenne et l'écart-type du train de l'étape 3. Il est donc
    disjoint du train et du test, et le train et le test restent ceux de l'étape 3.

    inputs :
        n_train (int) : taille du train de load_mnist (10 000)
        n_val   (int) : nombre d'images de validation
        root    (str) : dossier de MNIST
        seed    (int) : graine de load_mnist (même tirage)
    output :
        X_val (torch.Tensor, shape (n_val, 784)) : images de validation
        y_val (torch.Tensor, shape (n_val,))     : labels
    """
    train = datasets.MNIST(root, train=True, download=True)
    X_all = train.data.float().reshape(-1, 28 * 28) / 255.0
    y_all = train.targets.clone()
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(X_all.shape[0], generator=g)        # même tirage que load_mnist
    X_tr = X_all[idx[:n_train]]
    mean, std = X_tr.mean(), X_tr.std()
    idx_val = idx[n_train:n_train + n_val]
    return (X_all[idx_val] - mean) / std, y_all[idx_val]


# =====================================================================
# 2. Entraînement par SGD avec suivi train / validation et règle d'arrêt
# =====================================================================

def entraine_suivi(arch, X_train, y_train, X_val, y_val, B, lr, T_max, points, seed=0,
                   L_cible=None, patience=None):
    """SGD (sans momentum ni weight decay), même initialisation et même ordre des
    batchs que train_sgd de l'étape 3 pour une graine donnée. On évalue L et accuracy
    sur TOUT le train et TOUTE la validation aux mises à jour listées dans points.
    Le temps d'entraînement est chronométré SANS les évaluations.

    Règle d'arrêt (seulement si L_cible est donné), vérifiée à chaque point :
        - entraînement : arrêt dès que L_train <= L_cible ;
        - validation   : arrêt si L_val n'a pas baissé depuis patience mises à jour ;
                         on revient alors aux poids de meilleure L_val.
    Sinon, arrêt après T_max mises à jour.

    inputs :
        arch       (str)   : "mlp" ou "cnn"
        X_train, y_train, X_val, y_val (torch.Tensor) : données (le test n'est jamais vu)
        B          (int)   : taille de batch
        lr         (float) : pas eta
        T_max      (int)   : nombre maximal de mises à jour
        points     (array) : mises à jour où l'on évalue (0 compris)
        seed       (int)   : graine (initialisation et ordre des batchs)
        L_cible    (float) : loss d'entraînement visée, None = pas de règle d'arrêt
        patience   (int)   : patience de la règle de validation, en mises à jour
    output :
        model (nn.Module) : réseau final
        infos (dict) : "T" (mises à jour faites), "epoques", "temps" (s, sans les
                       évaluations), "arret" (raison), "historique" = {"t", "epoque",
                       "temps", "train_loss", "val_loss", "train_acc", "val_acc"}
    """
    model = make_model(arch, seed)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    n = X_train.shape[0]
    nb = math.ceil(n / B)                                  # mises à jour par époque
    points = set(int(p) for p in points if p <= T_max) | {0, T_max}

    hist = {k: [] for k in ("t", "epoque", "temps", "train_loss", "val_loss",
                            "train_acc", "val_acc")}
    meilleur = {"val": float("inf"), "t": 0, "poids": None}
    arret = f"budget de {T_max} mises à jour atteint"
    duree = 0.0

    def controle(t):
        tr_l, tr_a = evaluate(model, X_train, y_train)
        va_l, va_a = evaluate(model, X_val, y_val)
        for k, v in zip(hist, (t, t / nb, duree, tr_l, va_l, tr_a, va_a)):
            hist[k].append(v)
        if va_l < meilleur["val"]:
            meilleur.update(val=va_l, t=t, poids=get_params(model) if patience else None)
        return tr_l

    g = torch.Generator().manual_seed(seed + 1)            # graine de l'ordre des batchs
    t = 0
    controle(0)
    fini = False
    while not fini:
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, B):
            t0 = time.perf_counter()
            idx = perm[i:i + B]
            loss = loss_fn(model(X_train[idx]), y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            duree += time.perf_counter() - t0
            t += 1
            if t in points:
                tr_l = controle(t)
                if L_cible is not None and tr_l <= L_cible:
                    arret, fini = f"L_train ≤ {L_cible} (règle d'entraînement)", True
                elif patience and t - meilleur["t"] >= patience:
                    set_params(model, meilleur["poids"])
                    arret = (f"L_val sans baisse depuis {patience} mises à jour "
                             f"(règle de validation, retour à t = {meilleur['t']})")
                    fini = True
            if t >= T_max:
                fini = True
            if fini:
                break
    infos = {"T": t, "epoques": t / nb, "temps": duree, "arret": arret,
             "historique": {k: np.array(v) for k, v in hist.items()}}
    return model, infos


def _points_epoques(nb, E):
    """Mises à jour d'évaluation pour un budget de E époques de nb mises à jour :
    fin de chaque époque, plus 1/8, 1/4 et 1/2 de la première époque."""
    pts = {round(f * nb) for f in (0.125, 0.25, 0.5)} | {e * nb for e in range(E + 1)}
    return sorted(p for p in pts if p >= 0)


# =====================================================================
# 3. Les deux expériences (avec sauvegarde : pas de réentraînement)
# =====================================================================

def _cache_lit(cache, config):
    if cache and os.path.exists(cache):
        with open(cache) as f:
            c = json.load(f)
        if c.get("config") == config:
            return c["resultats"]
    return None


def _cache_ecrit(cache, config, resultats):
    if not cache:
        return
    sortie = {}
    for B, r in resultats.items():
        sortie[str(B)] = {k: v for k, v in r.items() if k != "model"}
        sortie[str(B)]["historique"] = {k: np.asarray(v).tolist()
                                        for k, v in r["historique"].items()}
    Path(cache).parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "w") as f:
        json.dump({"config": config, "resultats": sortie}, f)


def _lance(batch_sizes, X_train, y_train, X_val, y_val, X_test, y_test, config,
           T_max_de, points_de, L_cible, patience, cache, dossier, tag):
    """Entraîne (ou relit) un CNN par taille de batch et ajoute les métriques finales."""
    lu = _cache_lit(cache, config)
    resultats = {}
    os.makedirs(dossier, exist_ok=True)
    for B in batch_sizes:
        chemin = os.path.join(dossier, f"{tag}_B{B}_s{config['seed']}.pt")
        if lu is not None and str(B) in lu and os.path.exists(chemin):
            r = lu[str(B)]
            r["historique"] = {k: np.array(v) for k, v in r["historique"].items()}
            model = make_model(config["arch"], config["seed"])
            model.load_state_dict(torch.load(chemin))
            r["model"] = model
            resultats[B] = r
            continue
        nb = math.ceil(X_train.shape[0] / B)
        model, infos = entraine_suivi(config["arch"], X_train, y_train, X_val, y_val, B,
                                      config["lr"], T_max_de(nb), points_de(nb),
                                      seed=config["seed"], L_cible=L_cible, patience=patience)
        torch.save(model.state_dict(), chemin)
        resultats[B] = {"model": model, **infos}
        for nom, X, y in [("train", X_train, y_train), ("val", X_val, y_val),
                          ("test", X_test, y_test)]:      # test : évaluation finale seulement
            resultats[B][f"{nom}_loss"], resultats[B][f"{nom}_acc"] = evaluate(model, X, y)
        print(f"  B = {_fmt_B(B):>6} terminé : {infos['T']} mises à jour, "
              f"{infos['temps']:.0f} s ({infos['arret']})")
    _cache_ecrit(cache, config, resultats)
    return resultats


def experience_epoques(batch_sizes, E, X_train, y_train, X_val, y_val, X_test, y_test,
                       lr=0.1, seed=0, arch="cnn", cache=OUTPUT / "resultats_step4_epoques.json",
                       dossier=OUTPUT / "modeles_step4"):
    """Expérience A : même nombre d'époques E pour toutes les tailles de batch (donc
    E * n gradients d'exemples pour chacun, mais E * ceil(n / B) mises à jour).
    Évaluation sur train et validation à la fin de chaque époque (et à 1/8, 1/4, 1/2
    de la première), test seulement à la fin. Relit cache et modèles s'ils existent.

    inputs :
        batch_sizes (list) : tailles de batch B
        E           (int)  : nombre d'époques (le même pour tous)
        X_train, y_train, X_val, y_val, X_test, y_test (torch.Tensor) : données
        lr (float), seed (int), arch (str) : réglages communs
        cache (str), dossier (str) : sauvegarde des historiques (JSON) et des poids (.pt)
    output :
        resultats (dict) : resultats[B] = {"model", "T", "epoques", "temps", "arret",
                           "historique", "train_loss", "train_acc", "val_loss",
                           "val_acc", "test_loss", "test_acc"}
    """
    config = {"exp": "epoques", "arch": arch, "lr": lr, "seed": seed, "E": E,
              "n": int(X_train.shape[0]), "batch_sizes": list(batch_sizes)}
    res = _lance(batch_sizes, X_train, y_train, X_val, y_val, X_test, y_test, config,
                 T_max_de=lambda nb: E * nb, points_de=lambda nb: _points_epoques(nb, E),
                 L_cible=None, patience=None, cache=cache, dossier=dossier, tag=f"{arch}_E{E}")
    tableau_final(res, titre=f"Budget fixé : E = {E} époques, η = {lr}, graine {seed}")
    return res


def experience_loss_cible(batch_sizes, L_cible, X_train, y_train, X_val, y_val, X_test,
                          y_test, lr=0.1, seed=0, arch="cnn", controle=25, patience=2000,
                          E_max=1500, cache=OUTPUT / "resultats_step4_cible.json",
                          dossier=OUTPUT / "modeles_step4"):
    """Expérience B : chaque taille de batch est entraînée jusqu'à une loss
    d'entraînement comparable. Contrôle toutes les `controle` mises à jour (même
    fréquence pour tous les B) :
        - règle d'entraînement : arrêt dès que L_train <= L_cible ;
        - règle de validation  : arrêt si L_val ne baisse plus depuis `patience`
          mises à jour (retour aux poids de meilleure L_val) ;
        - budget maximal : E_max époques.
    Le test n'intervient dans aucune décision : il est évalué une fois à la fin.

    inputs :
        batch_sizes (list) : tailles de batch B
        L_cible  (float)   : loss d'entraînement visée
        X_train, y_train, X_val, y_val, X_test, y_test (torch.Tensor) : données
        lr, seed, arch     : réglages communs
        controle (int)     : période des contrôles, en mises à jour
        patience (int)     : patience de la règle de validation, en mises à jour
        E_max    (int)     : budget maximal en époques
        cache, dossier     : sauvegarde
    output :
        resultats (dict) : comme experience_epoques
    """
    config = {"exp": "cible", "arch": arch, "lr": lr, "seed": seed, "L_cible": L_cible,
              "controle": controle, "patience": patience, "E_max": E_max,
              "n": int(X_train.shape[0]), "batch_sizes": list(batch_sizes)}
    res = _lance(batch_sizes, X_train, y_train, X_val, y_val, X_test, y_test, config,
                 T_max_de=lambda nb: E_max * nb,
                 points_de=lambda nb: range(0, E_max * nb + 1, controle),
                 L_cible=L_cible, patience=patience, cache=cache, dossier=dossier,
                 tag=f"{arch}_cible{L_cible}")
    tableau_final(res, titre=f"Loss d'entraînement comparable : arrêt à L_train ≤ {L_cible}, "
                             f"η = {lr}, graine {seed}")
    for B, r in res.items():
        print(f"B = {_fmt_B(B):>6} : arrêt après {r['T']} mises à jour ({r['epoques']:.1f} "
              f"époques) : {r['arret']}")
    return res


# =====================================================================
# 4. Tableaux : métriques finales, vitesse de convergence, bilan
# =====================================================================

def tableau_final(resultats, titre=""):
    """Tableau Markdown des métriques finales : budget (époques, mises à jour, temps)
    puis loss et accuracy sur train, validation et test."""
    lignes = [f"**{titre}**", "",
              "| $B$ | époques | mises à jour | temps (s) | $L_{\\text{train}}$ | "
              "$L_{\\text{val}}$ | $L_{\\text{test}}$ | acc. train | acc. val | acc. test |",
              "|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for B, r in resultats.items():
        lignes.append(f"| {_fmt_B(B)} | {r['epoques']:.1f} | {r['T']} | {r['temps']:.0f} | "
                      f"{r['train_loss']:.4f} | {r['val_loss']:.4f} | {r['test_loss']:.4f} | "
                      f"{r['train_acc']:.2%} | {r['val_acc']:.2%} | {r['test_acc']:.2%} |")
    display(Markdown("\n".join(lignes)))


def vitesse_convergence(resultats, seuils=(0.5, 0.1, 0.05, 0.02)):
    """Vitesse de convergence : pour chaque B et chaque seuil s, premier point de
    contrôle où L_train <= s, exprimé en époques, en mises à jour et en secondes
    d'entraînement (« — » si le seuil n'est jamais atteint dans le budget).

    inputs :
        resultats (dict)  : sortie de experience_epoques ou experience_loss_cible
        seuils    (tuple) : seuils de loss d'entraînement
    output :
        aucun (affiche un tableau Markdown)
    """
    tete = " | ".join(f"$L_{{\\text{{train}}}} \\le {s}$" for s in seuils)
    lignes = [f"| $B$ | {tete} |", "|--:|" + "--:|" * len(seuils)]
    for B, r in resultats.items():
        h = r["historique"]
        cases = []
        for s in seuils:
            i = np.nonzero(h["train_loss"] <= s)[0]
            if len(i) == 0:
                cases.append("—")
            else:
                i = i[0]
                cases.append(f"{h['epoque'][i]:.2f} ép. / {int(h['t'][i])} m.à.j. / "
                             f"{h['temps'][i]:.0f} s")
        lignes.append(f"| {_fmt_B(B)} | " + " | ".join(cases) + " |")
    display(Markdown("\n".join(lignes)))


def tableau_bilan(resultats, E_tol=0.05):
    """Bilan Markdown : loss d'entraînement, coût, platitude (largeur où
    L_train <= E_tol, lambda_max) et généralisation (L_val − L_train, accuracy test)."""
    lignes = ["| $B$ | $L_{\\text{train}}$ | mises à jour | temps (s) | "
              f"largeur ($E_{{\\text{{tol}}}} = {E_tol}$) | $\\lambda_{{\\max}}$ | "
              "$L_{\\text{val}} - L_{\\text{train}}$ | $L_{\\text{test}} - L_{\\text{train}}$ | "
              "acc. test |",
              "|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for B, r in resultats.items():
        larg = "—" if r.get("largeur") is None else (
            "0 ($L_{\\text{train}} > E_{\\text{tol}}$)" if r["largeur"] == 0
            else f"{r['largeur']:.3f}")
        lam = f"{r['lambda_max']:.2f}" if "lambda_max" in r else "—"
        lignes.append(f"| {_fmt_B(B)} | {r['train_loss']:.4f} | {r['T']} | {r['temps']:.0f} | "
                      f"{larg} | {lam} | {r['val_loss'] - r['train_loss']:.4f} | "
                      f"{r['test_loss'] - r['train_loss']:.4f} | {r['test_acc']:.2%} |")
    display(Markdown("\n".join(lignes)))


# =====================================================================
# 5. Graphiques : convergence, coût, accuracy
# =====================================================================

def plot_convergence(resultats, titre="", L_cible=None):
    """L_train en fonction (1) des époques, (2) des mises à jour, (3) du temps
    d'entraînement : la même convergence vue avec trois unités de coût.

    inputs :
        resultats (dict) : sortie d'une des deux expériences
        titre     (str)  : complément de titre
        L_cible   (float): trace une ligne horizontale à cette loss (optionnel)
    output :
        fig (go.Figure)
    """
    axes = [("epoque", "époques"), ("t", "mises à jour (log)"),
            ("temps", "temps d'entraînement (s)")]
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True,
                        subplot_titles=["par époque", "par mise à jour", "par seconde de calcul"])
    for k, (B, r) in enumerate(resultats.items()):
        h = r["historique"]
        for j, (cle, _) in enumerate(axes):
            x, y = h[cle], h["train_loss"]
            if cle == "t":
                x, y = x[1:], y[1:]                       # pas de t = 0 en échelle log
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=_coul(k), width=2.5),
                                     name=f"B = {_fmt_B(B)}", legendgroup=str(B),
                                     showlegend=(j == 0),
                                     hovertemplate=f"B = {B}<br>x = %{{x:.3g}}<br>"
                                                   "L_train = %{y:.4f}<extra></extra>"),
                          row=1, col=j + 1)
    for j, (_, nom) in enumerate(axes):
        fig.update_xaxes(title_text=nom, row=1, col=j + 1)
        if L_cible is not None:
            fig.add_hline(y=L_cible, line=dict(color="black", dash="dash", width=1.2),
                          row=1, col=j + 1)
    fig.update_xaxes(type="log", row=1, col=2)
    fig.update_yaxes(type="log")
    fig.update_yaxes(title_text="L_train (log)", row=1, col=1)
    fig.update_layout(title=f"Convergence de la loss d'entraînement {titre}",
                      template="plotly_white", width=1200, height=430)
    return fig


def plot_train_val(resultats, titre="", x="epoque"):
    """L_train (trait plein) et L_val (tirets) en fonction des époques, une couleur par B,
    et accuracy de validation : on voit en même temps la convergence et le surapprentissage.

    inputs :
        resultats (dict) : sortie d'une des deux expériences
        titre     (str)  : complément de titre
        x         (str)  : "epoque" ou "t" (mises à jour)
    output :
        fig (go.Figure)
    """
    fig = make_subplots(rows=1, cols=2, subplot_titles=("loss : train (plein) et validation (tirets)",
                                                        "accuracy de validation"))
    for k, (B, r) in enumerate(resultats.items()):
        h = r["historique"]
        for quelle, dash in [("train", "solid"), ("val", "dash")]:
            fig.add_trace(go.Scatter(x=h[x], y=h[f"{quelle}_loss"], mode="lines",
                                     line=dict(color=_coul(k), width=2.2, dash=dash),
                                     name=f"B = {_fmt_B(B)}", legendgroup=str(B),
                                     showlegend=(quelle == "train"),
                                     hovertemplate=f"B = {B} ({quelle})<br>%{{x:.2f}}<br>"
                                                   "L = %{y:.4f}<extra></extra>"),
                          row=1, col=1)
        fig.add_trace(go.Scatter(x=h[x], y=h["val_acc"], mode="lines",
                                 line=dict(color=_coul(k), width=2.2), legendgroup=str(B),
                                 showlegend=False,
                                 hovertemplate=f"B = {B}<br>%{{x:.2f}}<br>acc val = %{{y:.2%}}"
                                               "<extra></extra>"),
                      row=1, col=2)
    fig.update_xaxes(title_text="époques" if x == "epoque" else "mises à jour")
    fig.update_yaxes(type="log", title_text="loss (log)", row=1, col=1)
    fig.update_yaxes(tickformat=".0%", range=[0.8, 1.0], row=1, col=2)
    fig.update_layout(title=f"Train et validation {titre}", template="plotly_white",
                      width=1200, height=430)
    return fig


def plot_cout(resultats, titre=""):
    """Coût de calcul pour chaque B : nombre de mises à jour (log), temps
    d'entraînement total (le nombre d'époques est écrit au-dessus) et temps par époque.

    inputs :
        resultats (dict) : sortie d'une des deux expériences
        titre     (str)  : complément de titre
    output :
        fig (go.Figure)
    """
    Bs = list(resultats)
    xs = [_fmt_B(B) for B in Bs]
    cols = [_coul(k) for k in range(len(Bs))]
    fig = make_subplots(rows=1, cols=3, subplot_titles=("mises à jour (log)",
                                                        "temps d'entraînement total (s)",
                                                        "temps par époque (s)"))
    maj = [resultats[B]["T"] for B in Bs]
    tps = [resultats[B]["temps"] for B in Bs]
    par_ep = [resultats[B]["temps"] / resultats[B]["epoques"] for B in Bs]
    nb_ep = [f"{r['epoques']:.0f} ép." for r in resultats.values()]
    fig.add_trace(go.Bar(x=xs, y=maj, marker_color=cols, text=maj, textposition="outside",
                         showlegend=False), row=1, col=1)
    fig.add_trace(go.Bar(x=xs, y=tps, marker_color=cols, text=nb_ep, textposition="outside",
                         showlegend=False, hovertemplate="%{y:.0f} s<extra></extra>"), row=1, col=2)
    fig.add_trace(go.Bar(x=xs, y=par_ep, marker_color=cols,
                         text=[f"{v:.2f}" for v in par_ep], textposition="outside",
                         showlegend=False), row=1, col=3)
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(range=[0, max(tps) * 1.2], row=1, col=2)
    fig.update_yaxes(range=[0, max(par_ep) * 1.25], row=1, col=3)
    fig.update_xaxes(title_text="taille de batch B", type="category")
    fig.update_layout(title=f"Coût de calcul {titre}", template="plotly_white",
                      width=1200, height=420)
    return fig


def plot_accuracy(resultats, titre=""):
    """Accuracy finale sur train, validation et test pour chaque B (barres groupées,
    valeur écrite au-dessus) : vérifie que les modèles restent utiles.

    inputs :
        resultats (dict) : sortie d'une des deux expériences
        titre     (str)  : complément de titre
    output :
        fig (go.Figure)
    """
    xs = [_fmt_B(B) for B in resultats]
    fig = go.Figure()
    for quelle, coul, nom in [("train", COUL_TRAIN, "train"), ("val", COUL_VAL, "validation"),
                              ("test", COUL_TEST, "test")]:
        v = [r[f"{quelle}_acc"] for r in resultats.values()]
        fig.add_trace(go.Bar(x=xs, y=v, name=nom, marker_color=coul,
                             text=[f"{a:.1%}" for a in v], textposition="outside"))
    vmin = min(r[f"{q}_acc"] for r in resultats.values() for q in ("train", "val", "test"))
    fig.update_yaxes(tickformat=".0%", range=[max(0, vmin - 0.05), 1.01], title_text="accuracy")
    fig.update_xaxes(title_text="taille de batch B", type="category")
    fig.update_layout(title=f"Accuracy finale {titre}", template="plotly_white", barmode="group",
                      width=900, height=420)
    return fig


# =====================================================================
# 6. Platitude : loss le long de la même direction (protocole de l'étape 3)
# =====================================================================

def coupes_direction(resultats, X_train, y_train, X_test, y_test, alphas, dir_seed=0,
                     E_tol=0.05, n_iter=20, n_hess=2000):
    """Protocole de l'étape 3 pour chaque modèle : direction d tirée avec la MÊME graine
    dir_seed, normalisée par filtre ; L_train et L_test en theta* + alpha d ; largeur
    de l'intervalle autour de 0 où L_train <= E_tol (Hochreiter & Schmidhuber, 0 si
    L_train(theta*) > E_tol) ; lambda_max de la Hessienne de L_train (n_hess premières
    images du train). Ajoute "coupe", "largeur", "alpha_moins", "alpha_plus" et
    "lambda_max" à chaque entrée, puis affiche le bilan.

    inputs :
        resultats (dict) : sortie d'une des deux expériences
        X_train, y_train, X_test, y_test (torch.Tensor) : données
        alphas    (array): valeurs de alpha
        dir_seed  (int)  : graine de la direction (commune)
        E_tol     (float): erreur tolérable
        n_iter, n_hess   : réglages de la puissance itérée
    output :
        resultats (dict) : le même dictionnaire, complété
    """
    for B, r in resultats.items():
        if "coupe" not in r or len(r["coupe"]["alphas"]) != len(alphas):
            d = random_direction(r["model"], seed=dir_seed)
            r["coupe"] = loss_alpha(r["model"], d, alphas, X_train, y_train, X_test, y_test)
            r["lambda_max"], _ = hessian_lambda_max(r["model"], X_train[:n_hess],
                                                    y_train[:n_hess], n_iter=n_iter)
        c = r["coupe"]
        am, ap, _, _ = _intervalle_tolerable(c["alphas"], c["train"], E_tol)
        r["alpha_moins"], r["alpha_plus"], r["largeur"] = am, ap, ap - am
    tableau_bilan(resultats, E_tol=E_tol)
    return resultats


def plot_coupes(resultats, E_tol=0.05, titre=""):
    """Coupes le long de la même direction, une couleur par B :
    (1) L_train(theta* + alpha d) avec E_tol et les bornes alpha_-, alpha_+ ;
    (2) remontée L_train(theta* + alpha d) − L_train(theta*), qui compare la forme
        des cuvettes même quand les minima n'ont pas la même loss ;
    (3) L_test(theta* + alpha d).

    inputs :
        resultats (dict) : sortie de coupes_direction
        E_tol     (float): erreur tolérable
        titre     (str)  : complément de titre
    output :
        fig (go.Figure)
    """
    fig = make_subplots(rows=1, cols=3,
                        subplot_titles=("L_train(θ* + α d)", "remontée L_train − L_train(θ*)",
                                        "L_test(θ* + α d)"))
    for k, (B, r) in enumerate(resultats.items()):
        c = r["coupe"]
        a = c["alphas"]
        i0 = int(np.argmin(np.abs(a)))
        for j, y in enumerate([c["train"], c["train"] - c["train"][i0], c["test"]]):
            fig.add_trace(go.Scatter(x=a, y=y, mode="lines", line=dict(color=_coul(k), width=2.3),
                                     name=f"B = {_fmt_B(B)}", legendgroup=str(B),
                                     showlegend=(j == 0),
                                     hovertemplate=f"B = {B}<br>α = %{{x:.2f}}<br>"
                                                   "%{y:.4f}<extra></extra>"),
                          row=1, col=j + 1)
        if r.get("largeur", 0) > 0:
            fig.add_trace(go.Scatter(x=[r["alpha_moins"], r["alpha_plus"]], y=[E_tol, E_tol],
                                     mode="markers", legendgroup=str(B), showlegend=False,
                                     marker=dict(color=_coul(k), size=10, symbol="line-ns-open",
                                                 line=dict(width=3)),
                                     hovertemplate=f"B = {B}<br>largeur = {r['largeur']:.3f}"
                                                   "<extra></extra>"),
                          row=1, col=1)
    fig.add_hline(y=E_tol, line=dict(color="black", dash="dash", width=1.3), row=1, col=1)
    fig.update_xaxes(title_text="α")
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(type="log", row=1, col=3)
    fig.update_yaxes(title_text="loss (log)", row=1, col=1)
    fig.update_yaxes(title_text="ΔL_train", row=1, col=2)
    fig.update_layout(title=f"Loss le long de la même direction d {titre} "
                            f"(tirets : E_tol = {E_tol})",
                      template="plotly_white", width=1250, height=440)
    return fig


def plot_comparaison(res_A, res_B, E_tol=0.05):
    """Résumé des deux expériences côte à côte, pour chaque B :
    L_train finale, largeur où L_train <= E_tol, lambda_max, accuracy de test.

    inputs :
        res_A (dict) : expérience A (époques fixées), après coupes_direction
        res_B (dict) : expérience B (loss comparable), après coupes_direction
        E_tol (float): erreur tolérable
    output :
        fig (go.Figure)
    """
    mesures = [("L_train finale (log)", "train_loss"), (f"largeur (E_tol = {E_tol})", "largeur"),
               ("λ_max (log)", "lambda_max"), ("accuracy de test", "test_acc")]
    fig = make_subplots(rows=1, cols=4, subplot_titles=[m[0] for m in mesures])
    for res, nom, coul in [(res_A, "A : époques fixées", "#8d99ae"),
                           (res_B, "B : loss comparable", "#2b2d42")]:
        xs = [_fmt_B(B) for B in res]
        for j, (_, cle) in enumerate(mesures):
            v = [r[cle] for r in res.values()]
            fig.add_trace(go.Bar(x=xs, y=v, name=nom, marker_color=coul, legendgroup=nom,
                                 showlegend=(j == 0), hovertemplate="%{y:.4g}<extra></extra>"),
                          row=1, col=j + 1)
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(type="log", row=1, col=3)
    acc = [r["test_acc"] for res in (res_A, res_B) for r in res.values()]
    fig.update_yaxes(tickformat=".0%", range=[max(0, min(acc) - 0.03), 1.0], row=1, col=4)
    fig.update_xaxes(title_text="B", type="category")
    fig.update_layout(title="Expérience A (même nombre d'époques) et expérience B "
                            "(même loss d'entraînement)",
                      template="plotly_white", barmode="group", width=1300, height=420)
    return fig
