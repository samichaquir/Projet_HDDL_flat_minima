import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# fonctions de l'étape 2 réutilisées telles quelles
from .utils_batch import load_mnist, MLP, evaluate, get_params, set_params, hessian_lambda_max

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "complements_mathys"


COUL_TRAIN = "#5b4bc4"
COUL_TEST = "#e8743b"
# une couleur par taille de batch (petit batch, grand batch)
COUL_B = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]


# =====================================================================
# 1. Le CNN et les données
# =====================================================================

class CNN(nn.Module):
    """Petit réseau convolutif pour MNIST :
        1x28x28 -> conv 5x5 (c1 filtres) -> ReLU -> max-pool 2x2 -> c1x14x14
                -> conv 5x5 (c2 filtres) -> ReLU -> max-pool 2x2 -> c2x7x7
                -> aplatissement (c2*49) -> linéaire -> 10 logits.
    Il prend en entrée les images aplaties (784 pixels), comme le MLP, et les remet
    en 1x28x28 : les deux architectures utilisent exactement les mêmes données.

    inputs (constructeur) :
        c1    (int) : nombre de filtres de la première convolution
        c2    (int) : nombre de filtres de la seconde convolution
        d_out (int) : nombre de classes (10)
    """

    def __init__(self, c1=8, c2=16, d_out=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Linear(c2 * 7 * 7, d_out)

    def forward(self, x):
        x = x.view(-1, 1, 28, 28)                    # vecteur de 784 pixels -> image
        return self.classifier(self.features(x).flatten(1))


def make_model(arch, seed=0):
    """Crée un réseau initialisé avec la graine seed (même graine = même theta_0).

    inputs :
        arch (str) : "mlp" (784 -> 256 -> 256 -> 10) ou "cnn" (CNN ci-dessus)
        seed (int) : graine de l'initialisation
    output :
        model (nn.Module) : réseau non entraîné
    """
    torch.manual_seed(seed)
    if arch == "mlp":
        return MLP(784, (256, 256), 10)
    if arch == "cnn":
        return CNN()
    raise ValueError(f"architecture inconnue : {arch}")


def compte_parametres(model):
    """Affiche le nombre de paramètres de chaque tenseur de poids et le total p.

    inputs :
        model (nn.Module) : réseau
    output :
        p (int) : nombre total de paramètres
    """
    print(f"{'paramètre':<24} | {'forme':<16} | {'nombre':>7}")
    p = 0
    for nom, t in model.named_parameters():
        print(f"{nom:<24} | {str(tuple(t.shape)):<16} | {t.numel():7d}")
        p += t.numel()
    print(f"{'total p':<24} | {'':<16} | {p:7d}")
    return p


def apercu_mnist(X_train, y_train, X_test, y_test, n_images=20):
    """Affiche la taille du split train / test et le nombre d'images par classe,
    et renvoie une figure avec les n_images premières images du train et leur label.

    inputs :
        X_train, y_train, X_test, y_test (torch.Tensor) : données (images aplaties)
        n_images (int) : nombre d'images affichées
    output :
        fig (go.Figure) : grille d'images
    """
    print(f"train : {X_train.shape[0]} images | test : {X_test.shape[0]} images | "
          f"{X_train.shape[1]} pixels par image")
    print(f"{'classe':>6} | " + " | ".join(f"{k:>4d}" for k in range(10)))
    print(f"{'train':>6} | " + " | ".join(f"{(y_train == k).sum().item():4d}" for k in range(10)))
    print(f"{'test':>6} | " + " | ".join(f"{(y_test == k).sum().item():4d}" for k in range(10)))

    imgs = X_train[:n_images].reshape(-1, 28, 28).numpy()
    fig = px.imshow(imgs, facet_col=0, facet_col_wrap=10, binary_string=True,
                    facet_col_spacing=0.01, facet_row_spacing=0.06)
    for i, ann in enumerate(fig.layout.annotations):
        k = int(ann.text.split("=")[-1])
        ann.text = f"y = {y_train[k].item()}"
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)
    fig.update_layout(title="Exemples d'images d'entraînement (après normalisation)",
                      width=900, height=260 if n_images <= 10 else 330,
                      margin=dict(l=10, r=10, t=60, b=10))
    return fig


# =====================================================================
# 2. Entraînement par SGD, avec ou sans suivi des loss
# =====================================================================

def train_sgd(arch, X_train, y_train, batch_size, lr, T, seed=0,
              X_test=None, y_test=None, eval_every=None):
    """Entraîne un réseau par SGD (sans momentum ni weight decay) pendant exactement
    T mises à jour. La graine fixe l'initialisation theta_0 et l'ordre des batchs.
    Si eval_every est donné, on évalue la loss et l'accuracy sur tout le train et
    tout le test toutes les eval_every mises à jour (courbes d'apprentissage).

    inputs :
        arch       (str)   : "mlp" ou "cnn"
        X_train, y_train (torch.Tensor) : données d'entraînement
        batch_size (int)   : taille de batch B
        lr         (float) : pas d'apprentissage eta
        T          (int)   : nombre total de mises à jour
        seed       (int)   : graine (initialisation et ordre des batchs)
        X_test, y_test (torch.Tensor) : données de test (seulement pour le suivi)
        eval_every (int)   : période du suivi, None pour ne pas suivre
    output :
        model (nn.Module) : réseau entraîné (ses poids sont theta*)
        infos (dict)      : "epoques", "temps" (s), et si suivi "historique" =
                            {"t", "train_loss", "test_loss", "train_acc", "test_acc"}
    """
    model = make_model(arch, seed)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=lr)

    hist = {"t": [], "train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}

    def suivi(t):
        tr_l, tr_a = evaluate(model, X_train, y_train)
        te_l, te_a = evaluate(model, X_test, y_test)
        for cle, val in zip(hist, (t, tr_l, te_l, tr_a, te_a)):
            hist[cle].append(val)

    n = X_train.shape[0]
    g = torch.Generator().manual_seed(seed + 1)       # graine de l'ordre des batchs
    t0 = time.time()
    t = 0
    if eval_every:
        suivi(0)
    while t < T:
        perm = torch.randperm(n, generator=g)         # nouvelle époque : on mélange
        for i in range(0, n, batch_size):
            if t >= T:
                break
            idx = perm[i:i + batch_size]
            loss = loss_fn(model(X_train[idx]), y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            t = t + 1
            if eval_every and t % eval_every == 0:
                suivi(t)
    infos = {"epoques": T / math.ceil(n / batch_size), "temps": time.time() - t0}
    if eval_every:
        infos["historique"] = {k: np.array(v) for k, v in hist.items()}
    return model, infos


def plot_apprentissage(historique, titre=""):
    """Courbes d'apprentissage : loss (échelle log) et accuracy, sur le train et le test,
    en fonction du nombre de mises à jour.

    inputs :
        historique (dict) : infos["historique"] renvoyé par train_sgd
        titre      (str)  : complément de titre
    output :
        fig (go.Figure) : figure Plotly
    """
    h = historique
    fig = make_subplots(rows=1, cols=2, subplot_titles=("loss (entropie croisée)", "accuracy"))
    for quelle, coul, nom in [("train", COUL_TRAIN, "train"), ("test", COUL_TEST, "test")]:
        fig.add_trace(go.Scatter(x=h["t"], y=h[f"{quelle}_loss"], mode="lines",
                                 line=dict(color=coul, width=2.5), name=nom, legendgroup=nom),
                      row=1, col=1)
        fig.add_trace(go.Scatter(x=h["t"], y=h[f"{quelle}_acc"], mode="lines",
                                 line=dict(color=coul, width=2.5), name=nom, legendgroup=nom,
                                 showlegend=False),
                      row=1, col=2)
    fig.update_xaxes(title_text="mises à jour t")
    fig.update_yaxes(type="log", title_text="loss (log)", row=1, col=1)
    fig.update_yaxes(tickformat=".0%", row=1, col=2)
    fig.update_layout(title=f"Courbes d'apprentissage {titre}", template="plotly_white",
                      width=1000, height=400)
    return fig


# =====================================================================
# 3. Loss le long d'une direction (même direction pour tous les modèles)
# =====================================================================

def random_direction(model, seed=0):
    """Direction aléatoire d normalisée par filtre (Li et al. 2018), valable pour les
    couches linéaires et convolutives. On tire r_i ~ N(0, 1) (même graine = même tirage),
    puis chaque filtre (une ligne de W pour une couche linéaire, un noyau c_in x 5 x 5
    pour une convolution) est remis à la norme du filtre correspondant de theta*.
    Les biais ne sont pas perturbés (d = 0).

    inputs :
        model (nn.Module) : réseau entraîné (theta*)
        seed  (int)       : graine du tirage r
    output :
        d (list de torch.Tensor) : direction, découpée comme model.parameters()
    """
    g = torch.Generator().manual_seed(seed)
    d = []
    for p in model.parameters():
        r = torch.randn(p.shape, generator=g)
        if p.dim() == 1:
            r = torch.zeros_like(r)
        else:
            forme = (p.shape[0],) + (1,) * (p.dim() - 1)
            norme_p = p.detach().reshape(p.shape[0], -1).norm(dim=1).reshape(forme)
            norme_r = r.reshape(p.shape[0], -1).norm(dim=1).reshape(forme)
            r = r / (norme_r + 1e-10) * norme_p
        d.append(r)
    return d


def loss_alpha(model, d, alphas, X_train, y_train, X_test, y_test):
    """Loss d'entraînement et de test en theta(alpha) = theta* + alpha d, pour chaque alpha
    (le modèle n'est pas modifié : on travaille sur une copie).

    inputs :
        model  (nn.Module)            : réseau entraîné (theta*)
        d      (list de torch.Tensor) : direction
        alphas (array)                : valeurs de alpha
        X_train, y_train, X_test, y_test (torch.Tensor) : données
    output :
        courbe (dict) : "alphas", "train", "test" (array des loss pour chaque alpha)
    """
    theta = get_params(model)
    m = copy.deepcopy(model)
    tr, te = [], []
    for a in alphas:
        set_params(m, [t + float(a) * di for t, di in zip(theta, d)])
        tr.append(evaluate(m, X_train, y_train)[0])
        te.append(evaluate(m, X_test, y_test)[0])
    return {"alphas": np.asarray(alphas, dtype=float), "train": np.array(tr), "test": np.array(te)}


def plot_coupe(courbe, titre=""):
    """Trace L_train et L_test le long de alpha pour un seul modèle (ordonnée log).

    inputs :
        courbe (dict) : sortie de loss_alpha
        titre  (str)  : complément de titre
    output :
        fig (go.Figure) : figure Plotly
    """
    a = courbe["alphas"]
    i0 = int(np.argmin(np.abs(a)))
    fig = go.Figure()
    for quelle, coul, nom in [("train", COUL_TRAIN, "L_train"), ("test", COUL_TEST, "L_test")]:
        fig.add_trace(go.Scatter(x=a, y=courbe[quelle], mode="lines",
                                 line=dict(color=coul, width=2.5), name=f"{nom}(θ* + α d)"))
        fig.add_trace(go.Scatter(x=[a[i0]], y=[courbe[quelle][i0]], mode="markers",
                                 marker=dict(color=coul, size=10), showlegend=False))
    fig.update_xaxes(title_text="α")
    fig.update_yaxes(type="log", title_text="loss (log)")
    fig.update_layout(title=f"Loss le long d'une direction aléatoire {titre}",
                      template="plotly_white", width=700, height=420)
    return fig


# =====================================================================
# 4. Grille d'entraînements : architectures x tailles de batch x graines
# =====================================================================

def entraine_grille(archs, batch_sizes, seeds, X_train, y_train, X_test, y_test, lr, T):
    """Entraîne un réseau pour chaque (architecture, taille de batch, graine), avec le même
    pas lr et le même nombre de mises à jour T, et affiche loss et accuracy finales.

    inputs :
        archs       (list)  : architectures ("mlp", "cnn")
        batch_sizes (list)  : tailles de batch B
        seeds       (list)  : graines (initialisation et ordre des batchs)
        X_train, y_train, X_test, y_test (torch.Tensor) : données
        lr          (float) : pas d'apprentissage eta
        T           (int)   : nombre de mises à jour
    output :
        resultats (dict) : resultats[(arch, B, seed)] = {"model", "epoques", "temps",
                           "train_loss", "train_acc", "test_loss", "test_acc"}
    """
    resultats = {}
    print(f"{'arch':>4} | {'B':>5} | {'graine':>6} | {'époques':>7} | {'L_train':>8} | "
          f"{'L_test':>8} | {'acc train':>9} | {'acc test':>8} | {'temps':>6}")
    for arch in archs:
        for B in batch_sizes:
            for s in seeds:
                model, infos = train_sgd(arch, X_train, y_train, B, lr, T, seed=s)
                tr_l, tr_a = evaluate(model, X_train, y_train)
                te_l, te_a = evaluate(model, X_test, y_test)
                resultats[(arch, B, s)] = {"model": model, **infos,
                                           "train_loss": tr_l, "train_acc": tr_a,
                                           "test_loss": te_l, "test_acc": te_a}
                print(f"{arch:>4} | {B:5d} | {s:6d} | {infos['epoques']:7.1f} | {tr_l:8.4f} | "
                      f"{te_l:8.4f} | {tr_a:9.2%} | {te_a:8.2%} | {infos['temps']:5.1f}s")
    return resultats


def evaluations_communes(resultats, X_train, y_train, X_test, y_test, alphas,
                         dir_seed=0, n_iter=20, n_hess=2000):
    """Évaluations identiques pour tous les modèles de la grille :
    - coupe L_train / L_test le long d'une direction aléatoire normalisée par filtre,
      tirée avec la MÊME graine dir_seed pour tous les modèles ;
    - lambda_max de la Hessienne de L_train (puissance itérée, sur les n_hess premières
      images du train, les mêmes pour tous les modèles).
    Ajoute "coupe" et "lambda_max" à chaque entrée de resultats et affiche un tableau
    moyenne ± écart-type sur les graines.

    inputs :
        resultats (dict)  : sortie de entraine_grille (modifié en place)
        X_train, y_train, X_test, y_test (torch.Tensor) : données
        alphas    (array) : valeurs de alpha pour la coupe
        dir_seed  (int)   : graine de la direction (commune à tous les modèles)
        n_iter    (int)   : itérations de la puissance itérée
        n_hess    (int)   : nombre d'images du train pour la Hessienne
    output :
        resultats (dict) : le même dictionnaire, complété
    """
    Xh, yh = X_train[:n_hess], y_train[:n_hess]
    for cle, r in resultats.items():
        model = r["model"]
        d = random_direction(model, seed=dir_seed)
        r["coupe"] = loss_alpha(model, d, alphas, X_train, y_train, X_test, y_test)
        r["lambda_max"], _ = hessian_lambda_max(model, Xh, yh, n_iter=n_iter)

    print(f"{'arch':>4} | {'B':>5} | {'L_train':>15} | {'L_test':>15} | "
          f"{'L_test − L_train':>16} | {'acc test':>15} | {'λ_max':>13}")
    for arch, B in _groupes(resultats):
        rs = [r for (a, b, _), r in resultats.items() if (a, b) == (arch, B)]

        def ms(f):
            v = np.array([f(r) for r in rs])
            return v.mean(), v.std()

        tl, te = ms(lambda r: r["train_loss"]), ms(lambda r: r["test_loss"])
        gap = ms(lambda r: r["test_loss"] - r["train_loss"])
        acc, lam = ms(lambda r: r["test_acc"]), ms(lambda r: r["lambda_max"])
        print(f"{arch:>4} | {B:5d} | {tl[0]:.4f} ± {tl[1]:.4f} | {te[0]:.4f} ± {te[1]:.4f} | "
              f"{gap[0]:7.4f} ± {gap[1]:.4f} | {acc[0]:6.2%} ± {acc[1]:.2%} | "
              f"{lam[0]:6.2f} ± {lam[1]:.2f}")
    return resultats


def _groupes(resultats):
    """Liste ordonnée des couples (arch, B) présents dans resultats."""
    vus = []
    for (a, b, _) in resultats:
        if (a, b) not in vus:
            vus.append((a, b))
    return vus


def plot_coupes_grille(resultats, quelle="train"):
    """Coupes L(theta* + alpha d) de tous les modèles, même direction (même graine) :
    un graphique par architecture, une couleur par taille de batch, une courbe par graine.

    inputs :
        resultats (dict) : sortie de evaluations_communes
        quelle    (str)  : "train" ou "test"
    output :
        fig (go.Figure) : figure Plotly
    """
    archs = list(dict.fromkeys(a for (a, _, _) in resultats))
    Bs = list(dict.fromkeys(b for (_, b, _) in resultats))
    nom = "L_train" if quelle == "train" else "L_test"
    fig = make_subplots(rows=1, cols=len(archs), shared_yaxes=True,
                        subplot_titles=[arch.upper() for arch in archs])
    for j, arch in enumerate(archs):
        for k, B in enumerate(Bs):
            premier = True
            for (a, b, s), r in resultats.items():
                if (a, b) != (arch, B):
                    continue
                c = r["coupe"]
                fig.add_trace(go.Scatter(x=c["alphas"], y=c[quelle], mode="lines",
                                         line=dict(color=COUL_B[k % len(COUL_B)], width=2),
                                         name=f"B = {B}", legendgroup=str(B),
                                         showlegend=(j == 0 and premier),
                                         hovertemplate=f"{arch} B = {B} graine {s}<br>"
                                                       f"α = %{{x:.2f}}<br>{nom} = %{{y:.4f}}<extra></extra>"),
                              row=1, col=j + 1)
                premier = False
    fig.update_xaxes(title_text="α")
    fig.update_yaxes(type="log")
    fig.update_yaxes(title_text=f"{nom} (log)", row=1, col=1)
    fig.update_layout(title=f"{nom}(θ* + α d), même direction pour tous les modèles "
                            f"(une courbe par graine)",
                      template="plotly_white", width=1100, height=450)
    return fig


def plot_resume_grille(resultats):
    """Barres moyenne ± écart-type (sur les graines) pour chaque (architecture, B) :
    L_test − L_train, accuracy de test et lambda_max ; les points sont les graines.

    inputs :
        resultats (dict) : sortie de evaluations_communes
    output :
        fig (go.Figure) : figure Plotly
    """
    mesures = [("écart L_test − L_train", lambda r: r["test_loss"] - r["train_loss"]),
               ("accuracy de test", lambda r: r["test_acc"]),
               ("λ_max (Hessienne de L_train)", lambda r: r["lambda_max"])]
    Bs = list(dict.fromkeys(b for (_, b, _) in resultats))
    archs = list(dict.fromkeys(a for (a, _, _) in resultats))
    fig = make_subplots(rows=1, cols=3, subplot_titles=[m[0] for m in mesures])
    for j, (_, f) in enumerate(mesures):
        for k, B in enumerate(Bs):
            coul = COUL_B[k % len(COUL_B)]
            moy, et, xs, pts = [], [], [], []
            for arch in archs:
                v = [f(r) for (a, b, _), r in resultats.items() if (a, b) == (arch, B)]
                moy.append(np.mean(v))
                et.append(np.std(v))
                xs += [arch.upper()] * len(v)
                pts += v
            fig.add_trace(go.Bar(x=[a.upper() for a in archs], y=moy, name=f"B = {B}",
                                 marker_color=coul, offsetgroup=str(B), legendgroup=str(B),
                                 error_y=dict(type="data", array=et), showlegend=(j == 0)),
                          row=1, col=j + 1)
            fig.add_trace(go.Scatter(x=xs, y=pts, mode="markers", offsetgroup=str(B),
                                     marker=dict(color="black", size=5), legendgroup=str(B),
                                     showlegend=False, hovertemplate="%{y:.4f}<extra></extra>"),
                          row=1, col=j + 1)
    fig.update_yaxes(tickformat=".1%", row=1, col=2)
    fig.update_layout(title="Évaluations communes (moyenne ± écart-type sur 3 graines)",
                      template="plotly_white", width=1200, height=420, barmode="group",
                      scattermode="group")
    return fig


# =====================================================================
# 5. Platitude au sens de Hochreiter & Schmidhuber (1997)
# =====================================================================

def _intervalle_tolerable(a, L, E_tol):
    """Bornes alpha_- < 0 < alpha_+ de la composante connexe autour de alpha = 0 où
    L(alpha) <= E_tol (interpolation linéaire entre deux points de la grille).
    Si L ne dépasse pas E_tol avant le bord de la grille, la borne est le bord
    et le booléen correspondant vaut True (largeur sous-estimée)."""
    i0 = int(np.argmin(np.abs(a)))
    if L[i0] > E_tol:
        return a[i0], a[i0], False, False
    bornes, coupe_bord = [], []
    for pas in (-1, 1):
        i = i0
        while 0 <= i + pas < len(a) and L[i + pas] <= E_tol:
            i += pas
        j = i + pas
        if 0 <= j < len(a):
            t = (E_tol - L[i]) / (L[j] - L[i])        # L(i) <= E_tol < L(j)
            bornes.append(a[i] + t * (a[j] - a[i]))
            coupe_bord.append(False)
        else:
            bornes.append(a[i])
            coupe_bord.append(True)
    return bornes[0], bornes[1], coupe_bord[0], coupe_bord[1]


def plot_minimum_plat(resultats, E_tol=0.05):
    """Platitude d'un minimum au sens de Hochreiter & Schmidhuber (1997), restreinte à la
    direction aléatoire d commune à tous les modèles : on fixe une erreur tolérable E_tol
    (la même pour tous) et on mesure la largeur de l'intervalle connexe autour de alpha = 0
    où L_train(theta* + alpha d) <= E_tol (les « minima acceptables »). Plus l'intervalle
    est large, plus le minimum est plat ; log2(2 / largeur) est le nombre de bits
    nécessaires pour donner alpha dans [-1, 1] avec cette précision (argument MDL).
    Affiche un tableau moyenne ± écart-type sur les graines et trace les coupes.

    inputs :
        resultats (dict)  : sortie de evaluations_communes (contient "coupe")
        E_tol     (float) : erreur d'entraînement tolérable (fixée, commune à tous)
    output :
        fig (go.Figure) : L_train(theta* + alpha d) pour chaque modèle, avec E_tol et
                          les bornes alpha_-, alpha_+ de chaque intervalle
    (ajoute aussi "alpha_moins", "alpha_plus", "largeur", "bits" à chaque entrée de resultats)
    """
    archs = list(dict.fromkeys(a for (a, _, _) in resultats))
    Bs = list(dict.fromkeys(b for (_, b, _) in resultats))
    bord = False
    for r in resultats.values():
        c = r["coupe"]
        am, ap, bm, bp = _intervalle_tolerable(c["alphas"], c["train"], E_tol)
        r["alpha_moins"], r["alpha_plus"] = am, ap
        r["largeur"] = ap - am
        r["bits"] = math.log2(2 / r["largeur"]) if r["largeur"] > 0 else float("inf")
        bord = bord or bm or bp

    print(f"E_tol = {E_tol}")
    print(f"{'arch':>4} | {'B':>5} | {'α_-':>14} | {'α_+':>14} | {'largeur':>14} | "
          f"{'bits log2(2/largeur)':>20} | {'L_test − L_train':>16}")
    for arch, B in _groupes(resultats):
        rs = [r for (a, b, _), r in resultats.items() if (a, b) == (arch, B)]

        def ms(cle):
            v = np.array([r[cle] for r in rs])
            return f"{v.mean():6.3f} ± {v.std():.3f}"

        gap = np.array([r["test_loss"] - r["train_loss"] for r in rs])
        print(f"{arch:>4} | {B:5d} | {ms('alpha_moins'):>14} | {ms('alpha_plus'):>14} | "
              f"{ms('largeur'):>14} | {ms('bits'):>20} | {gap.mean():7.4f} ± {gap.std():.4f}")
    if bord:
        print("attention : pour au moins un modèle, L_train reste sous E_tol jusqu'au bord "
              "de la grille (largeur sous-estimée)")

    fig = make_subplots(rows=1, cols=len(archs), shared_yaxes=True,
                        subplot_titles=[arch.upper() for arch in archs])
    for j, arch in enumerate(archs):
        for k, B in enumerate(Bs):
            coul = COUL_B[k % len(COUL_B)]
            premier = True
            for (a, b, s), r in resultats.items():
                if (a, b) != (arch, B):
                    continue
                c = r["coupe"]
                fig.add_trace(go.Scatter(x=c["alphas"], y=c["train"], mode="lines",
                                         line=dict(color=coul, width=2),
                                         name=f"B = {B}", legendgroup=str(B),
                                         showlegend=(j == 0 and premier),
                                         hovertemplate=f"{arch} B = {B} graine {s}<br>"
                                                       "α = %{x:.2f}<br>L_train = %{y:.4f}<extra></extra>"),
                              row=1, col=j + 1)
                fig.add_trace(go.Scatter(x=[r["alpha_moins"], r["alpha_plus"]], y=[E_tol, E_tol],
                                         mode="markers", legendgroup=str(B), showlegend=False,
                                         marker=dict(color=coul, size=9, symbol="line-ns-open",
                                                     line=dict(width=3)),
                                         hovertemplate=f"{arch} B = {B} graine {s}<br>"
                                                       f"largeur = {r['largeur']:.3f}<extra></extra>"),
                              row=1, col=j + 1)
                premier = False
        fig.add_hline(y=E_tol, line=dict(color="black", dash="dash", width=1.5),
                      row=1, col=j + 1)
    fig.add_annotation(x=1, y=math.log10(E_tol), xref="x domain", yref="y", text="E_tol",
                       showarrow=False, yshift=10, xanchor="right")
    fig.update_xaxes(title_text="α")
    fig.update_yaxes(type="log")
    fig.update_yaxes(title_text="L_train (log)", row=1, col=1)
    fig.update_layout(title=f"Minimum plat (Hochreiter & Schmidhuber) : intervalle où "
                            f"L_train(θ* + α d) ≤ E_tol = {E_tol}",
                      template="plotly_white", width=1100, height=450)
    return fig


# =====================================================================
# 6. Platitude et généralisation du CNN (sans réentraîner)
# =====================================================================

def _tableau_plotly(t):
    """Décode un tableau stocké dans une sortie Plotly enregistrée (liste ou
    {"dtype", "bdata"} encodé en base64)."""
    import base64
    if isinstance(t, dict) and "bdata" in t:
        return np.frombuffer(base64.b64decode(t["bdata"]), dtype=np.dtype(t["dtype"])).astype(float)
    return np.asarray(t, dtype=float)


def charge_resultats_notebook(chemin=Path(__file__).with_name("complement_mlp_cnn_shifts.ipynb"),
                             cache=OUTPUT / "resultats_step3.json"):
    """Reconstruit les résultats de la grille (sections 3.1 à 3.4) à partir des sorties
    DÉJÀ ENREGISTRÉES dans le notebook, sans réentraîner ni réévaluer aucun modèle :
    - coupes L_train et L_test (même direction dir_seed = 0) : données des figures
      tracées par plot_coupes_grille (« L_train = » et « L_test = » dans le survol) ;
    - accuracies et nombre d'époques : tableau texte affiché par entraine_grille.
    L_train et L_test du minimum sont les valeurs des coupes en alpha = 0 (pleine précision).
    Le résultat est aussi écrit dans `cache` (JSON) : si les sorties du notebook sont
    effacées plus tard, il est relu depuis ce fichier.

    inputs :
        chemin (str) : notebook dont on lit les sorties
        cache  (str) : fichier JSON de sauvegarde (None pour ne pas en utiliser)
    output :
        resultats (dict) : resultats[(arch, B, seed)] = {"coupe": {"alphas", "train", "test"},
                           "train_loss", "test_loss", "train_acc", "test_acc", "epoques"}
                           (même format que entraine_grille + evaluations_communes, sans
                           le modèle ni lambda_max)
    """
    import json
    import os
    import re

    def depuis_brut(brut):
        res = {}
        for e in brut:
            c = {k: np.array(e["coupe"][k]) for k in ("alphas", "train", "test")}
            res[(e["arch"], e["B"], e["seed"])] = {**{k: v for k, v in e.items()
                                                      if k not in ("arch", "B", "seed", "coupe")},
                                                   "coupe": c}
        return res

    coupes, infos = {}, {}
    if os.path.exists(chemin):
        with open(chemin, encoding="utf-8") as f:
            nb = json.load(f)
        motif_survol = re.compile(r"^(\w+) B = (\d+) graine (\d+)<br>.*(L_train|L_test) =")
        motif_ligne = re.compile(r"^\s*(mlp|cnn)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|"
                                 r"\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)%\s*\|\s*([\d.]+)%")
        for cell in nb["cells"]:
            for o in cell.get("outputs", []):
                fig = o.get("data", {}).get("application/vnd.plotly.v1+json")
                if fig is not None:
                    for t in fig["data"]:
                        m = motif_survol.match(t.get("hovertemplate") or "")
                        if m is None:
                            continue
                        cle = (m.group(1), int(m.group(2)), int(m.group(3)))
                        quelle = "train" if m.group(4) == "L_train" else "test"
                        c = coupes.setdefault(cle, {})
                        if quelle not in c:          # première figure trouvée
                            c["alphas"] = _tableau_plotly(t["x"])
                            c[quelle] = _tableau_plotly(t["y"])
                texte = "".join(o.get("text", [])) if o.get("output_type") == "stream" else ""
                for ligne in texte.splitlines():
                    m = motif_ligne.match(ligne)
                    if m:
                        infos[(m.group(1), int(m.group(2)), int(m.group(3)))] = {
                            "epoques": float(m.group(4)),
                            "train_acc": float(m.group(7)) / 100,
                            "test_acc": float(m.group(8)) / 100}

    cles = [k for k, c in coupes.items() if "train" in c and "test" in c]
    if not cles:
        if cache is not None and os.path.exists(cache):
            with open(cache, encoding="utf-8") as f:
                brut = json.load(f)
            print(f"sorties absentes du notebook : résultats relus dans {cache}")
            return depuis_brut(brut)
        raise RuntimeError("aucune coupe trouvée dans les sorties du notebook ni dans le cache : "
                           "exécuter les sections 3.1 à 3.4")

    resultats = {}
    for cle in cles:
        c = coupes[cle]
        i0 = int(np.argmin(np.abs(c["alphas"])))
        resultats[cle] = {"coupe": c, "train_loss": float(c["train"][i0]),
                          "test_loss": float(c["test"][i0]), **infos.get(cle, {})}
    if cache is not None:
        brut = [{"arch": a, "B": b, "seed": s,
                 **{k: v for k, v in r.items() if k != "coupe"},
                 "coupe": {k: r["coupe"][k].tolist() for k in ("alphas", "train", "test")}}
                for (a, b, s), r in resultats.items()]
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "w", encoding="utf-8") as f:
            json.dump(brut, f)
    print(f"{len(resultats)} modèles relus dans les sorties de {chemin} (aucun réentraînement)")
    return resultats


def selection_resultats(resultats, arch="cnn", batch_sizes=None):
    """Garde les modèles d'une architecture et de certaines tailles de batch.

    inputs :
        resultats   (dict) : resultats[(arch, B, seed)]
        arch        (str)  : architecture gardée
        batch_sizes (list) : tailles de batch gardées (None : les deux plus petites)
    output :
        sel (dict) : sous-dictionnaire, trié par (B, graine)
    """
    Bs = sorted({b for (a, b, _) in resultats if a == arch})
    if batch_sizes is None:
        batch_sizes = Bs[:2]
    cles = sorted(k for k in resultats if k[0] == arch and k[1] in batch_sizes)
    return {k: resultats[k] for k in cles}


TIRETS_GRAINE = ["solid", "dash", "dot", "dashdot"]


def plot_coupes_tolerance(resultats, E_tol=0.05, quelle="train"):
    """Superpose les coupes L(theta*_B + alpha d) de tous les modèles de `resultats` sur un
    seul graphique (ordonnée log) : une couleur par taille de batch, un style de trait par
    graine. Ajoute l'erreur tolérable E_tol (tirets noirs) et, sur cette ligne, les bornes
    alpha_-, alpha_+ de l'intervalle où L_train <= E_tol pour chaque modèle (section 4).

    inputs :
        resultats (dict)  : resultats[(arch, B, seed)] contenant "coupe"
        E_tol     (float) : erreur d'entraînement tolérable
        quelle    (str)   : "train" ou "test" (les bornes sont toujours calculées sur L_train)
    output :
        fig (go.Figure) : figure Plotly
    """
    nom = "L<sub>train</sub>" if quelle == "train" else "L<sub>test</sub>"
    Bs = list(dict.fromkeys(b for (_, b, _) in resultats))
    seeds = list(dict.fromkeys(s for (_, _, s) in resultats))
    archs = list(dict.fromkeys(a for (a, _, _) in resultats))
    fig = go.Figure()
    for (a, B, s), r in resultats.items():
        coul = COUL_B[Bs.index(B) % len(COUL_B)]
        c = r["coupe"]
        am, ap, _, _ = _intervalle_tolerable(c["alphas"], c["train"], E_tol)
        fig.add_trace(go.Scatter(x=c["alphas"], y=c[quelle], mode="lines",
                                 line=dict(color=coul, width=2.5,
                                           dash=TIRETS_GRAINE[seeds.index(s) % len(TIRETS_GRAINE)]),
                                 name=f"B = {B}, graine {s}", legendgroup=f"{B}-{s}",
                                 hovertemplate=f"B = {B} graine {s}<br>α = %{{x:.2f}}<br>"
                                               f"{nom} = %{{y:.4f}}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[am, ap], y=[E_tol, E_tol], mode="markers",
                                 legendgroup=f"{B}-{s}", showlegend=False,
                                 marker=dict(color=coul, size=11, symbol="line-ns-open",
                                             line=dict(width=3)),
                                 hovertemplate=f"B = {B} graine {s}<br>α<sub>−</sub> = {am:.3f}, α<sub>+</sub> = {ap:.3f}"
                                               f"<br>largeur = {ap - am:.3f}<extra></extra>"))
    fig.add_hline(y=E_tol, line=dict(color="black", dash="dash", width=1.5))
    fig.add_annotation(x=1, y=math.log10(E_tol), xref="x domain", yref="y",
                       text=f"E<sub>tol</sub> = {E_tol}", showarrow=False, yshift=10, xanchor="right")
    fig.update_xaxes(title_text="α")
    fig.update_yaxes(type="log", title_text=f"{nom}(θ*<sub>B</sub> + α d) (log)")
    fig.update_layout(title=f"{'/'.join(a.upper() for a in archs)} : {nom} le long de la même "
                            f"direction, bornes de l'intervalle où L<sub>train</sub> ≤ E<sub>tol</sub>",
                      template="plotly_white", width=900, height=470,
                      legend=dict(title="taille de batch, graine", orientation="v",
                                  x=1.02, xanchor="left", y=1, yanchor="top"))
    return fig


def tableau_platitude(resultats, E_tol=0.05):
    """Classe les modèles du plus plat au moins plat, au sens de Hochreiter & Schmidhuber
    restreint à la direction d : largeur de l'intervalle connexe autour de alpha = 0 où
    L_train(theta* + alpha d) <= E_tol (plus c'est large, plus c'est plat).
    Donne aussi l'écart de généralisation G = L_test − L_train (plus petit = meilleur)
    et son rang. Le tableau est un simple tableau Markdown (format rapport, en-têtes LaTeX).

    inputs :
        resultats (dict)  : resultats[(arch, B, seed)] contenant "coupe", "train_loss", "test_loss"
        E_tol     (float) : erreur d'entraînement tolérable
    output :
        tab (IPython.display.Markdown) : tableau trié par largeur décroissante
    """
    from IPython.display import Markdown
    lignes, bord = [], False
    for (a, B, s), r in resultats.items():
        c = r["coupe"]
        am, ap, bm, bp = _intervalle_tolerable(c["alphas"], c["train"], E_tol)
        larg = ap - am
        bord = bord or bm or bp
        lignes.append({"B": B, "s": s, "am": am, "ap": ap, "larg": larg,
                       "bits": math.log2(2 / larg) if larg > 0 else float("inf"),
                       "tr": r["train_loss"], "te": r["test_loss"],
                       "G": r["test_loss"] - r["train_loss"],
                       "acc": r.get("test_acc", float("nan"))})
    lignes.sort(key=lambda l: -l["larg"])
    rangs_G = _rangs([l["G"] for l in lignes]).astype(int)

    def f(x, n):
        return f"{x:.{n}f}".replace(".", ",").replace("-", "−") if np.isfinite(x) else "—"

    tolerance = f(E_tol, 2).replace(",", "{,}")
    md = [f"**Classement du plus plat (rang 1) au moins plat**, $E_{{\\text{{tol}}}} = {tolerance}$\n",
          "| rang | $B$ | graine | $\\alpha_-$ | $\\alpha_+$ | largeur $\\alpha_+ - \\alpha_-$ | "
          "bits $\\log_2 \\frac{2}{\\alpha_+ - \\alpha_-}$ | $L_{\\text{train}}$ | $L_{\\text{test}}$ | "
          "$G = L_{\\text{test}} - L_{\\text{train}}$ | rang de $G$ | accuracy de test |",
          "|:-:|:-:|:-:|--:|--:|--:|--:|--:|--:|--:|:-:|--:|"]
    for i, (l, rg) in enumerate(zip(lignes, rangs_G), start=1):
        acc = f"{f(100 * l['acc'], 2)} %" if np.isfinite(l["acc"]) else "—"
        md.append(f"| {i} | {l['B']} | {l['s']} | {f(l['am'], 3)} | {f(l['ap'], 3)} | "
                  f"**{f(l['larg'], 3)}** | {f(l['bits'], 3)} | {f(l['tr'], 4)} | {f(l['te'], 4)} | "
                  f"**{f(l['G'], 4)}** | {rg} | {acc} |")
    if bord:
        md.append("\n*Attention : pour au moins un modèle, $L_{\\text{train}}$ reste sous "
                  "$E_{\\text{tol}}$ jusqu'au bord de la grille (largeur sous-estimée).*")
    return Markdown("\n".join(md))


def _rangs(v):
    """Rangs (1 = plus petit) d'un vecteur, ex aequo au rang moyen."""
    v = np.asarray(v, dtype=float)
    ordre = np.argsort(v)
    r = np.empty(len(v))
    r[ordre] = np.arange(1, len(v) + 1)
    for x in np.unique(v):
        r[v == x] = r[v == x].mean()
    return r


def plot_platitude_generalisation(resultats, E_tol=0.05):
    """Un point par modèle en abscisse, rangés du plus plat au moins plat (largeur de
    l'intervalle où L_train <= E_tol), et en ordonnée son écart de généralisation
    G = L_test − L_train (couleur = taille de batch). La largeur est rappelée sur l'axe
    de droite. Affiche les corrélations largeur / G (Pearson et Spearman), sur tous les
    modèles puis à taille de batch fixée.

    inputs :
        resultats (dict)  : resultats[(arch, B, seed)] contenant "coupe", "train_loss", "test_loss"
        E_tol     (float) : erreur d'entraînement tolérable
    output :
        fig (go.Figure) : figure Plotly
    """
    pts = []
    for (a, B, s), r in resultats.items():
        c = r["coupe"]
        am, ap, _, _ = _intervalle_tolerable(c["alphas"], c["train"], E_tol)
        pts.append({"B": B, "s": s, "largeur": ap - am, "G": r["test_loss"] - r["train_loss"]})
    pts.sort(key=lambda p: -p["largeur"])
    Bs = list(dict.fromkeys(b for (_, b, _) in resultats))
    xlab = [f"B = {p['B']}<br>graine {p['s']}" for p in pts]

    def correl(ps):
        w = np.array([p["largeur"] for p in ps])
        g = np.array([p["G"] for p in ps])
        pear = np.corrcoef(w, g)[0, 1]
        spear = np.corrcoef(_rangs(w), _rangs(g))[0, 1]
        return pear, spear

    print("corrélation entre largeur (platitude) et G = L_test − L_train "
          "(négative : plus plat => plus petit G)")
    pear, spear = correl(pts)
    print(f"  tous les modèles ({len(pts)}) : Pearson = {pear:+.2f} | Spearman = {spear:+.2f}")
    for B in Bs:
        ps = [p for p in pts if p["B"] == B]
        if len(ps) > 2:
            pear, spear = correl(ps)
            print(f"  B = {B:<5} ({len(ps)} graines) : Pearson = {pear:+.2f} | Spearman = {spear:+.2f}")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=xlab, y=[p["largeur"] for p in pts], mode="lines+markers",
                             line=dict(color="#9a9a9a", width=1.5, dash="dot"),
                             marker=dict(color="#9a9a9a", size=8, symbol="diamond"),
                             name="largeur α<sub>+</sub> − α<sub>−</sub> (axe de droite)",
                             hovertemplate="largeur = %{y:.3f}<extra></extra>"),
                  secondary_y=True)
    for k, B in enumerate(Bs):
        idx = [i for i, p in enumerate(pts) if p["B"] == B]
        fig.add_trace(go.Scatter(x=[xlab[i] for i in idx], y=[pts[i]["G"] for i in idx],
                                 mode="markers", name=f"G, B = {B}",
                                 marker=dict(color=COUL_B[k % len(COUL_B)], size=14,
                                             line=dict(color="black", width=1)),
                                 customdata=[pts[i]["largeur"] for i in idx],
                                 hovertemplate="G = %{y:.4f}<br>largeur = %{customdata:.3f}"
                                               "<extra></extra>"),
                      secondary_y=False)
    fig.update_xaxes(title_text="modèles, du plus plat (gauche) au moins plat (droite)",
                     categoryorder="array", categoryarray=xlab)
    fig.update_yaxes(title_text="G = L<sub>test</sub> − L<sub>train</sub>", secondary_y=False)
    fig.update_yaxes(title_text=f"largeur α<sub>+</sub> − α<sub>−</sub> où L<sub>train</sub> ≤ {E_tol}", secondary_y=True,
                     showgrid=False)
    fig.update_layout(title="Platitude du minimum et écart de généralisation G",
                      template="plotly_white", width=900, height=450,
                      legend=dict(orientation="v", x=1.08, xanchor="left", y=1, yanchor="top"))
    return fig


# =====================================================================
# 6. Covariate shift sur le test : meilleur et pire minimum (section 5.5)
# =====================================================================

def modeles_extremes(resultats, E_tol=0.05):
    """Clés du modèle le plus plat (rang 1) et du moins plat (dernier rang), avec le même
    classement que tableau_platitude (largeur de l'intervalle où L_train <= E_tol).

    inputs :
        resultats (dict)  : resultats[(arch, B, seed)] contenant "coupe"
        E_tol     (float) : erreur d'entraînement tolérable
    output :
        meilleur, pire (tuple) : clés (arch, B, seed) du rang 1 et du dernier rang
    """
    larg = {}
    for cle, r in resultats.items():
        c = r["coupe"]
        am, ap, _, _ = _intervalle_tolerable(c["alphas"], c["train"], E_tol)
        larg[cle] = ap - am
    ordre = sorted(larg, key=lambda k: -larg[k])
    return ordre[0], ordre[-1]


def charge_modele(cle, X_train, y_train, lr, T, resultats_grille=None,
                  dossier=OUTPUT / "modeles_step3"):
    """Récupère le réseau entraîné theta*_{B,s} de la section 3.1, sans relancer la grille :
    1. dans resultats_grille (variable `resultats` de la section 3.1 si le noyau l'a encore) ;
    2. sinon dans dossier/<arch>_B<B>_s<seed>.pt (sauvegarde d'un appel précédent) ;
    3. sinon en réentraînant CE SEUL modèle avec train_sgd et les mêmes réglages (même graine
       => même theta_0 et même ordre des batchs, donc le même theta*), puis en le sauvegardant.

    inputs :
        cle              (tuple) : (arch, B, seed)
        X_train, y_train (torch.Tensor) : données d'entraînement
        lr, T            (float, int)   : réglages de la section 3
        resultats_grille (dict)  : sortie de entraine_grille, ou None
        dossier          (str)   : dossier des sauvegardes
    output :
        model (nn.Module) : réseau entraîné
    """
    import os
    arch, B, s = cle
    if resultats_grille is not None and "model" in resultats_grille.get(cle, {}):
        print(f"{arch} B = {B} graine {s} : modèle repris de la section 3.1")
        return resultats_grille[cle]["model"]
    chemin = os.path.join(dossier, f"{arch}_B{B}_s{s}.pt")
    model = make_model(arch, s)
    if os.path.exists(chemin):
        model.load_state_dict(torch.load(chemin))
        print(f"{arch} B = {B} graine {s} : modèle relu dans {chemin}")
        return model
    print(f"{arch} B = {B} graine {s} : réentraînement de ce seul modèle (mêmes réglages)...")
    model, infos = train_sgd(arch, X_train, y_train, B, lr, T, seed=s)
    os.makedirs(dossier, exist_ok=True)
    torch.save(model.state_dict(), chemin)
    print(f"   {infos['temps']:.0f}s, sauvegardé dans {chemin}")
    return model


def jeux_shiftes(X, X_ref, shifts=(("bruit", 0.3), ("translation", 1.0), ("contraste", 0.3)),
                 seed=0):
    """Fabrique un jeu shifté par type de shift à partir du MÊME jeu de base X, avec
    apply_shift_param de shifts.py et la MÊME graine pour tous les jeux.
    Les shifts travaillent sur des pixels dans [0, 1] : on dénormalise X (mu et sigma du
    train retrouvés depuis X_ref, car le pixel 0 du train devient min(X_ref) et le pixel 1
    devient max(X_ref)), on applique le shift, puis on renormalise avec les mêmes mu, sigma.

    inputs :
        X      (torch.Tensor, (N, 784)) : jeu de base normalisé (ici le test)
        X_ref  (torch.Tensor)           : train normalisé (sert à retrouver mu et sigma)
        shifts (tuple) : couples (kind, paramètre), kind parmi "bruit", "translation",
                         "contraste" (voir shifts.py)
        seed   (int)   : graine des shifts (la même pour tous les jeux)
    output :
        jeux (list de dict) : un dict par shift {"kind", "param", "nom", "X"}
    """
    from donnees.shifts import apply_shift_param
    sigma = 1.0 / (X_ref.max() - X_ref.min())
    mu = -X_ref.min() * sigma
    X01 = X * sigma + mu                               # pixels dans [0, 1]
    jeux = []
    for kind, p in shifts:
        Xs = apply_shift_param(X01, kind, p, seed)
        jeux.append({"kind": kind, "param": p, "nom": f"{kind} ({NOM_PARAM[kind]} = {p})",
                     "X": (Xs - mu) / sigma})
    return jeux


NOM_PARAM = {"bruit": "σ", "translation": "d", "contraste": "c"}
COUL_SHIFT = {"bruit": "#e8743b", "translation": "#2ca02c", "contraste": "#b5179e"}


def apercu_shifts(X, jeux, y=None, i=0):
    """Une même image de test, sans shift puis avec chacun des shifts de `jeux`.

    inputs :
        X    (torch.Tensor) : jeu de base normalisé
        jeux (list)         : sortie de jeux_shiftes
        y    (torch.Tensor) : labels (le label est rappelé dans le titre), ou None
        i    (int)          : indice de l'image montrée
    output :
        fig (go.Figure) : figure Plotly
    """
    versions = [("sans shift", X)] + [(j["nom"], j["X"]) for j in jeux]
    fig = make_subplots(rows=1, cols=len(versions), horizontal_spacing=0.02,
                        subplot_titles=[n for n, _ in versions])
    for k, (_, Xv) in enumerate(versions, start=1):
        fig.add_trace(go.Heatmap(z=Xv[i].reshape(28, 28).numpy()[::-1],
                                 zmin=float(X.min()), zmax=float(X.max()),
                                 colorscale="gray", showscale=False), row=1, col=k)
    fig.update_xaxes(visible=False)
    for k in range(1, len(versions) + 1):      # chaque image garde un rapport 1:1 (carrée)
        fig.update_yaxes(visible=False, scaleanchor=f"x{k if k > 1 else ''}", scaleratio=1,
                         constrain="domain", row=1, col=k)
    lab = f" (label {int(y[i])})" if y is not None else ""
    fig.update_layout(title=f"La même image de test{lab}, sans shift et avec les 3 shifts",
                      template="plotly_white", width=900, height=300)
    return fig


def coupe_shifts(model, alphas, X_train, y_train, jeux, y_test, dir_seed=0):
    """L_train(theta* + alpha d) sur le train et L_test(theta* + alpha d) sur chaque jeu de
    test shifté, avec la même direction d qu'en section 3.2 (random_direction, dir_seed).
    Donne aussi, au minimum (alpha = 0), L_train, L_test, accuracy et G = L_test − L_train
    pour chaque shift.

    inputs :
        model    (nn.Module) : réseau entraîné (theta*)
        alphas   (array)     : valeurs de alpha
        X_train, y_train (torch.Tensor) : train (sans shift)
        jeux     (list)      : sortie de jeux_shiftes
        y_test   (torch.Tensor) : labels du test (les mêmes pour tous les jeux)
        dir_seed (int)       : graine de la direction
    output :
        res (dict) : "alphas", "train" (array), "test" (list d'arrays, une par shift),
                     "kinds", "noms", "train_loss", "test_loss", "test_acc", "G" (listes)
    """
    d = random_direction(model, seed=dir_seed)
    theta = get_params(model)
    m = copy.deepcopy(model)
    tr, te = [], [[] for _ in jeux]
    for a in alphas:
        set_params(m, [t + float(a) * di for t, di in zip(theta, d)])
        tr.append(evaluate(m, X_train, y_train)[0])
        for k, j in enumerate(jeux):
            te[k].append(evaluate(m, j["X"], y_test)[0])
    L0, _ = evaluate(model, X_train, y_train)
    ev = [evaluate(model, j["X"], y_test) for j in jeux]
    return {"alphas": np.asarray(alphas, dtype=float), "train": np.array(tr),
            "test": [np.array(t) for t in te],
            "kinds": [j["kind"] for j in jeux], "noms": [j["nom"] for j in jeux],
            "train_loss": L0, "test_loss": [e[0] for e in ev], "test_acc": [e[1] for e in ev],
            "G": [e[0] - L0 for e in ev]}


def plot_coupe_shifts(res, titre=""):
    """Sur un même graphique (ordonnée log) : L_train(theta* + alpha d) et les courbes
    L_test(theta* + alpha d) sur chaque jeu de test shifté (une couleur par shift).

    inputs :
        res   (dict) : sortie de coupe_shifts
        titre (str)  : complément de titre (quel modèle)
    output :
        fig (go.Figure) : figure Plotly
    """
    a = res["alphas"]
    i0 = int(np.argmin(np.abs(a)))
    courbes = [("L<sub>train</sub> (sans shift)", res["train"], COUL_TRAIN)]
    courbes += [(f"L<sub>test</sub>, {n}", t, COUL_SHIFT.get(k, "gray"))
                for k, n, t in zip(res["kinds"], res["noms"], res["test"])]
    fig = go.Figure()
    for nom, y, coul in courbes:
        fig.add_trace(go.Scatter(x=a, y=y, mode="lines", name=nom,
                                 line=dict(color=coul, width=2.5),
                                 hovertemplate="α = %{x:.2f}<br>loss = %{y:.4f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[a[i0]], y=[y[i0]], mode="markers", showlegend=False,
                                 marker=dict(color=coul, size=9),
                                 hovertemplate="α = 0<br>loss = %{y:.4f}<extra></extra>"))
    fig.update_xaxes(title_text="α")
    fig.update_yaxes(type="log", title_text="loss en θ* + α d (log)")
    fig.update_layout(title=f"L<sub>train</sub> et L<sub>test</sub> sur les 3 tests shiftés {titre}",
                      template="plotly_white", width=900, height=450,
                      legend=dict(x=1.02, xanchor="left", y=1, yanchor="top"))
    return fig


def plot_generalisation_shifts(res_par_modele):
    """Écart de généralisation G = L_test(shifté) − L_train au minimum, pour chaque modèle
    et chaque shift : 2 modèles x 3 shifts = 6 points (abscisse = shift, une couleur par
    modèle). Affiche aussi le tableau des valeurs.

    inputs :
        res_par_modele (dict) : {nom du modèle: sortie de coupe_shifts}
    output :
        fig (go.Figure) : figure Plotly
    """
    w = max(len(nom) for nom in res_par_modele)
    ws = max(len(n) for r in res_par_modele.values() for n in r["noms"])
    print(f"{'modèle':>{w}} | {'shift':>{ws}} | {'L_train':>8} | {'L_test':>8} | "
          f"{'acc test':>8} | {'G':>8}")
    fig = go.Figure()
    for k, (nom, r) in enumerate(res_par_modele.items()):
        for n, te, acc, g in zip(r["noms"], r["test_loss"], r["test_acc"], r["G"]):
            print(f"{nom:>{w}} | {n:>{ws}} | {r['train_loss']:8.4f} | {te:8.4f} | "
                  f"{acc:8.2%} | {g:8.4f}")
        fig.add_trace(go.Scatter(x=r["noms"], y=r["G"], mode="markers", name=nom,
                                 marker=dict(color=COUL_B[k % len(COUL_B)], size=14,
                                             line=dict(color="black", width=1)),
                                 customdata=np.c_[r["test_loss"], r["test_acc"]],
                                 hovertemplate="G = %{y:.4f}<br>L_test = %{customdata[0]:.4f}"
                                               "<br>acc test = %{customdata[1]:.2%}<extra></extra>"))
    fig.update_xaxes(title_text="shift appliqué au test")
    fig.update_yaxes(title_text="G = L<sub>test</sub>(shifté) − L<sub>train</sub>", rangemode="tozero")
    fig.update_layout(title="Généralisation sous covariate shift : modèle le plus plat et le moins plat",
                      template="plotly_white", width=900, height=450,
                      legend=dict(x=1.02, xanchor="left", y=1, yanchor="top"))
    return fig


EPAISSEUR_SHIFT = {"bruit": 1.5, "translation": 3.5, "contraste": 6.5}
SYMBOLE_SHIFT = {"bruit": "circle", "translation": "square", "contraste": "diamond"}


def plot_G_severites(modeles, X_train, y_train, X_test, y_test, niveaux, seed=0):
    """Écart de généralisation G = L_test(shifté) − L_train au minimum, en fonction du niveau
    de sévérité (1, 2, 3), pour chaque type de shift et chaque modèle : 2 modèles x 3 shifts
    = 6 courbes. Couleur = modèle (bleu, rouge), épaisseur du trait = type de shift.
    Tous les jeux shiftés partent du même test X_test, avec la même graine.

    inputs :
        modeles (dict) : {nom du modèle: nn.Module}
        X_train, y_train, X_test, y_test (torch.Tensor) : données (normalisées)
        niveaux (dict) : {kind: (paramètre sévérité 1, sévérité 2, sévérité 3)}
        seed    (int)  : graine des shifts
    output :
        fig (go.Figure) : figure Plotly
    """
    kinds = list(niveaux)
    n_sev = len(next(iter(niveaux.values())))
    jeux = {k: jeux_shiftes(X_test, X_train, shifts=[(k, p) for p in niveaux[k]], seed=seed)
            for k in kinds}
    xlab = [f"sévérité {s + 1}<br>" + "<br>".join(f"{k} {NOM_PARAM[k]} = {niveaux[k][s]}"
                                                   for k in kinds) for s in range(n_sev)]
    couleurs = ["#1f4fd1", "#d62728"]
    w = max(len(n) for n in modeles)
    print(f"{'modèle':>{w}} | {'shift':>11} | " + " | ".join(f"G sév. {s + 1:<2}" for s in range(n_sev)))
    fig = go.Figure()
    for i, (nom, m) in enumerate(modeles.items()):
        L0, _ = evaluate(m, X_train, y_train)
        for k in kinds:
            ev = [evaluate(m, j["X"], y_test) for j in jeux[k]]
            G = [e[0] - L0 for e in ev]
            print(f"{nom:>{w}} | {k:>11} | " + " | ".join(f"{g:10.4f}" for g in G)
                  + "   (acc : " + ", ".join(f"{e[1]:.2%}" for e in ev) + ")")
            fig.add_trace(go.Scatter(
                x=xlab, y=G, mode="lines+markers", name=k,
                legendgroup=nom, legendgrouptitle_text=nom if k == kinds[0] else None,
                line=dict(color=couleurs[i % 2], width=EPAISSEUR_SHIFT.get(k, 2)),
                marker=dict(color=couleurs[i % 2], size=9, symbol=SYMBOLE_SHIFT.get(k, "circle")),
                customdata=np.c_[[j["param"] for j in jeux[k]], [e[1] for e in ev]],
                hovertemplate=f"{nom}<br>{k} {NOM_PARAM[k]} = %{{customdata[0]}}<br>G = %{{y:.4f}}"
                              "<br>acc test = %{customdata[1]:.2%}<extra></extra>"))
    fig.update_xaxes(title_text="niveau de sévérité du shift", categoryorder="array",
                     categoryarray=xlab)
    fig.update_yaxes(title_text="G = L<sub>test</sub>(shifté) − L<sub>train</sub>", rangemode="tozero")
    fig.update_layout(title="G selon la sévérité : couleur = modèle, épaisseur = type de shift",
                      template="plotly_white", width=950, height=520,
                      legend=dict(x=1.02, xanchor="left", y=1, yanchor="top", groupclick="toggleitem"))
    return fig


def plot_G_severites_mpl(modeles, X_train, y_train, X_test, y_test, niveaux, seed=0):
    """Même graphique que plot_G_severites, avec matplotlib : G = L_test(shifté) − L_train
    au minimum en fonction du niveau de sévérité (1, 2, 3), 6 courbes (2 modèles x 3 shifts).
    Couleur = modèle (bleu, rouge), épaisseur du trait = type de shift.

    inputs :
        modeles (dict) : {nom du modèle: nn.Module}
        X_train, y_train, X_test, y_test (torch.Tensor) : données (normalisées)
        niveaux (dict) : {kind: (paramètre sévérité 1, sévérité 2, sévérité 3)}
        seed    (int)  : graine des shifts
    output :
        fig (matplotlib.figure.Figure) : figure matplotlib
    """
    import matplotlib.pyplot as plt
    kinds = list(niveaux)
    n_sev = len(next(iter(niveaux.values())))
    jeux = {k: jeux_shiftes(X_test, X_train, shifts=[(k, p) for p in niveaux[k]], seed=seed)
            for k in kinds}
    x = np.arange(1, n_sev + 1)
    xlab = [f"sévérité {s + 1}\n" + "\n".join(f"{k} {NOM_PARAM[k]} = {niveaux[k][s]}"
                                               for k in kinds) for s in range(n_sev)]
    couleurs = ["#1f4fd1", "#d62728"]
    marqueurs = {"bruit": "o", "translation": "s", "contraste": "D"}
    fig, ax = plt.subplots(figsize=(13, 5.5))
    for i, (nom, m) in enumerate(modeles.items()):
        L0, _ = evaluate(m, X_train, y_train)
        for k in kinds:
            G = [evaluate(m, j["X"], y_test)[0] - L0 for j in jeux[k]]
            ax.plot(x, G, color=couleurs[i % 2], lw=EPAISSEUR_SHIFT.get(k, 2),
                    marker=marqueurs.get(k, "o"), ms=7, label=f"{nom} — {k}")
    ax.set_xticks(x)
    ax.set_xticklabels(xlab)
    ax.set_xlabel("niveau de sévérité du shift")
    ax.set_ylabel(r"$G = L_{\mathrm{test}}(\mathrm{shifté}) - L_{\mathrm{train}}$")
    ax.set_ylim(bottom=0)
    ax.set_title("G selon la sévérité : couleur = modèle, épaisseur = type de shift")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    fig.tight_layout()
    return fig
