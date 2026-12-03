import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from torchvision import datasets


# couleurs des tailles de batch (de la plus petite à la plus grande)
COULEURS = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd", "#8c564b", "#17becf"]
COUL_TRAIN = "#5b4bc4"
COUL_TEST = "#e8743b"


# =====================================================================
# 1. Batchs, mises à jour et époques
# =====================================================================

def plot_epoque_B(n, batch_sizes, T):
    """Calcule et trace le nombre d'époques en fonction de la taille de batch B,
    pour un nombre de mises à jour T fixé :
        mises à jour par époque = ceil(n / B),   époques = T / ceil(n / B).
    Affiche aussi le tableau des valeurs.

    inputs :
        n           (int)  : nombre d'images d'entraînement
        batch_sizes (list) : tailles de batch B
        T           (int)  : nombre total de mises à jour (le même pour tous les B)
    output :
        fig (go.Figure) : diagramme en barres (axe des époques en échelle log)
    """
    maj_par_epoque = [math.ceil(n / B) for B in batch_sizes]
    epoques = [T / k for k in maj_par_epoque]

    print(f"{'B':>6} | {'mises à jour / époque':>21} | {'époques':>8}")
    for B, k, e in zip(batch_sizes, maj_par_epoque, epoques):
        print(f"{B:6d} | {k:21d} | {e:8.1f}")

    fig = go.Figure(go.Bar(x=[str(B) for B in batch_sizes], y=epoques,
                           text=[f"{e:.1f}" for e in epoques], textposition="outside",
                           marker_color="#5b4bc4"))
    fig.update_layout(title=f"Nombre d'époques pour T = {T} mises à jour (n = {n})",
                      template="plotly_white", width=700, height=420)
    fig.update_xaxes(title_text="taille de batch B", type="category")
    fig.update_yaxes(title_text="nombre d'époques (log)", type="log")
    return fig


# =====================================================================
# 2. Entraînement du MLP
# =====================================================================

def load_mnist(n_train=10000, root="./data", seed=0):
    """Charge MNIST : n_train images d'entraînement tirées au hasard parmi les 60 000
    officielles, et les 10 000 images de test officielles. Les images sont aplaties
    (784 pixels) et normalisées avec la moyenne et l'écart-type du train seulement.

    inputs :
        n_train (int) : nombre d'images d'entraînement gardées
        root    (str) : dossier où MNIST est (ou sera) téléchargé
        seed    (int) : graine du tirage des images d'entraînement
    output :
        X_train (torch.Tensor, shape (n_train, 784)) : images d'entraînement
        y_train (torch.Tensor, shape (n_train,))     : labels d'entraînement (0 à 9)
        X_test  (torch.Tensor, shape (10000, 784))   : images de test
        y_test  (torch.Tensor, shape (10000,))       : labels de test
    """
    train = datasets.MNIST(root, train=True, download=True)
    test = datasets.MNIST(root, train=False, download=True)

    # pixels entre 0 et 1, images aplaties
    X_all = train.data.float().reshape(-1, 28 * 28) / 255.0
    y_all = train.targets.clone()
    X_test = test.data.float().reshape(-1, 28 * 28) / 255.0
    y_test = test.targets.clone()

    # sous-ensemble aléatoire du train
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(X_all.shape[0], generator=g)[:n_train]
    X_train = X_all[idx]
    y_train = y_all[idx]

    # normalisation avec les statistiques du train uniquement
    mean = X_train.mean()
    std = X_train.std()
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std
    return X_train, y_train, X_test, y_test


class MLP(nn.Module):
    """Perceptron multicouche : 784 -> 256 -> 256 -> 10, activations ReLU.
    La sortie est le vecteur des 10 logits (le softmax est dans la loss).

    inputs (constructeur) :
        d_in   (int)   : dimension de l'entrée (784 pour MNIST)
        hidden (tuple) : tailles des couches cachées
        d_out  (int)   : nombre de classes (10)
    """

    def __init__(self, d_in=784, hidden=(256, 256), d_out=10):
        super().__init__()
        couches = []
        d_prec = d_in
        for h in hidden:
            couches.append(nn.Linear(d_prec, h))
            couches.append(nn.ReLU())
            d_prec = h
        couches.append(nn.Linear(d_prec, d_out))   # dernière couche : logits
        self.net = nn.Sequential(*couches)

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def evaluate(model, X, y, chunk=5000):
    """Loss (entropie croisée moyenne) et accuracy du modèle sur tout (X, y),
    sans gradient ni mise à jour des poids.

    inputs :
        model (nn.Module)    : réseau
        X     (torch.Tensor) : images
        y     (torch.Tensor) : labels
        chunk (int)          : nombre d'images traitées à la fois (mémoire)
    output :
        loss (float) : L(theta) = moyenne de -log p_theta(y_i | x_i)
        acc  (float) : proportion de bonnes prédictions
    """
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    somme_loss = 0.0
    n_bons = 0
    for i in range(0, X.shape[0], chunk):
        logits = model(X[i:i + chunk])
        somme_loss = somme_loss + loss_fn(logits, y[i:i + chunk]).item()
        n_bons = n_bons + (logits.argmax(dim=1) == y[i:i + chunk]).sum().item()
    return somme_loss / X.shape[0], n_bons / X.shape[0]


def train_sgd(X_train, y_train, batch_size, lr, T, hidden=(256, 256), seed=0):
    """Entraîne un MLP avec SGD (sans momentum) pendant exactement T mises à jour :
    theta_{t+1} = theta_t - lr * g_t, où g_t est le gradient de la loss sur un batch.
    Le train est parcouru par époques : à chaque époque on mélange les images puis on
    les découpe en batchs de taille batch_size ; on s'arrête dès que T mises à jour
    sont faites (éventuellement au milieu d'une époque).

    inputs :
        X_train, y_train (torch.Tensor) : données d'entraînement
        batch_size (int)   : taille de batch B
        lr         (float) : pas d'apprentissage eta
        T          (int)   : nombre total de mises à jour
        hidden     (tuple) : tailles des couches cachées
        seed       (int)   : graine (même initialisation theta_0 pour tous les B)
    output :
        model (MLP)   : réseau entraîné (ses poids sont theta*)
        infos (dict)  : "epoques" (nombre d'époques faites), "temps" (secondes)
    """
    torch.manual_seed(seed)
    model = MLP(X_train.shape[1], hidden, 10)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=lr)

    n = X_train.shape[0]
    g = torch.Generator().manual_seed(seed + 1)   # graine de l'ordre des batchs
    t0 = time.time()
    t = 0
    while t < T:
        perm = torch.randperm(n, generator=g)     # nouvelle époque : on mélange
        for i in range(0, n, batch_size):
            if t >= T:
                break
            idx = perm[i:i + batch_size]
            loss = loss_fn(model(X_train[idx]), y_train[idx])   # loss du batch
            opt.zero_grad()
            loss.backward()                                     # g_t
            opt.step()                                          # theta <- theta - lr * g_t
            t = t + 1
    infos = {"epoques": T / math.ceil(n / batch_size), "temps": time.time() - t0}
    return model, infos


def entraine_batch_sizes(X_train, y_train, X_test, y_test, batch_sizes, lr, T,
                         hidden=(256, 256), seed=0):
    """Entraîne un MLP par taille de batch, chacun avec T mises à jour, la même
    initialisation et le même pas lr ; affiche loss et accuracy finales (train et test).

    inputs :
        X_train, y_train, X_test, y_test (torch.Tensor) : données
        batch_sizes (list)  : tailles de batch B
        lr          (float) : pas d'apprentissage eta
        T           (int)   : nombre de mises à jour (le même pour tous les B)
        hidden      (tuple) : tailles des couches cachées
        seed        (int)   : graine commune
    output :
        resultats (dict) : resultats[B] = {"model", "epoques", "temps",
                           "train_loss", "train_acc", "test_loss", "test_acc"}
    """
    resultats = {}
    print(f"{'B':>6} | {'époques':>7} | {'L_train':>8} | {'L_test':>8} | "
          f"{'acc train':>9} | {'acc test':>8} | {'temps':>6}")
    for B in batch_sizes:
        model, infos = train_sgd(X_train, y_train, B, lr, T, hidden=hidden, seed=seed)
        tr_l, tr_a = evaluate(model, X_train, y_train)
        te_l, te_a = evaluate(model, X_test, y_test)
        resultats[B] = {"model": model, **infos, "train_loss": tr_l, "train_acc": tr_a,
                        "test_loss": te_l, "test_acc": te_a}
        print(f"{B:6d} | {infos['epoques']:7.1f} | {tr_l:8.4f} | {te_l:8.4f} | "
              f"{tr_a:9.2%} | {te_a:8.2%} | {infos['temps']:5.1f}s")
    return resultats


# =====================================================================
# 3. La loss en fonction de theta (le long de alpha)
# =====================================================================

def get_params(model):
    """Copie des poids theta du modèle, découpés par couche (W1, b1, W2, b2, W3, b3).

    inputs :
        model (nn.Module) : réseau
    output :
        theta (list de torch.Tensor) : copie des paramètres
    """
    return [p.detach().clone() for p in model.parameters()]


def set_params(model, theta):
    """Remplace les poids du modèle par theta (à la main, sans rétropropagation).

    inputs :
        model (nn.Module)            : réseau (modifié en place)
        theta (list de torch.Tensor) : nouveaux poids, découpés comme model.parameters()
    output :
        aucun
    """
    with torch.no_grad():
        for p, t in zip(model.parameters(), theta):
            p.copy_(t)


def random_direction(model, seed=0):
    """Direction aléatoire d normalisée par filtre (Li et al. 2018).
    Étape 2 : r de même taille que theta*, r_i ~ N(0, 1).
    Étape 3 : chaque ligne j de chaque matrice W (poids entrants du neurone j) est remise
    à la norme de la ligne j de W* ; les biais ne sont pas perturbés (d = 0).

    inputs :
        model (nn.Module) : réseau entraîné (donne theta* : formes et normes des lignes)
        seed  (int)       : graine (même graine = même tirage r pour tous les modèles)
    output :
        d (list de torch.Tensor) : direction, découpée comme model.parameters()
    """
    g = torch.Generator().manual_seed(seed)
    d = []
    for p in model.parameters():
        r = torch.randn(p.shape, generator=g)
        if p.dim() == 1:
            r = torch.zeros_like(r)                              # biais : d = 0
        else:
            norme_p = p.detach().norm(dim=1, keepdim=True)       # norme de chaque ligne de W*
            norme_r = r.norm(dim=1, keepdim=True)                # norme de chaque ligne de r
            r = r / (norme_r + 1e-10) * norme_p
        d.append(r)
    return d


def loss_alpha(model, d, alphas, X_train, y_train, X_test, y_test):
    """Étape 5 : loss d'entraînement et de test en theta(alpha) = theta* + alpha d,
    pour chaque alpha (le modèle n'est pas modifié : on travaille sur une copie).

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


def loss_alpha_batch_sizes(resultats, X_train, y_train, X_test, y_test, alphas, seed=0):
    """Pour chaque taille de batch B : direction aléatoire normalisée autour de theta*_B
    (même graine pour tous les B), puis L_train et L_test le long de alpha.

    inputs :
        resultats (dict)  : sortie de entraine_batch_sizes
        X_train, y_train, X_test, y_test (torch.Tensor) : données
        alphas    (array) : valeurs de alpha
        seed      (int)   : graine de la direction aléatoire
    output :
        courbes (dict) : courbes[B] = sortie de loss_alpha
    """
    courbes = {}
    for B in resultats:
        model = resultats[B]["model"]
        d = random_direction(model, seed=seed)
        courbes[B] = loss_alpha(model, d, alphas, X_train, y_train, X_test, y_test)
    return courbes


def plot_loss_alpha(courbes, quelle="train", log_y=True):
    """Trace la loss d'entraînement ou de test le long de alpha, un graphique par taille
    de batch. Le point marque le minimum trouvé par SGD (alpha = 0) ; pour le test,
    le losange marque le minimum de L_test le long de la coupe.

    inputs :
        courbes (dict) : sortie de loss_alpha_batch_sizes
        quelle  (str)  : "train" ou "test"
        log_y   (bool) : ordonnée en échelle log
    output :
        fig (go.Figure) : figure Plotly
    """
    couleur = COUL_TRAIN if quelle == "train" else COUL_TEST
    nom = "L_train" if quelle == "train" else "L_test"
    Bs = list(courbes)
    fig = make_subplots(rows=1, cols=len(Bs), shared_yaxes=True,
                        subplot_titles=[f"B = {B}" for B in Bs], horizontal_spacing=0.015)
    for j, B in enumerate(Bs):
        c = courbes[B]
        a, L = c["alphas"], c[quelle]
        i0 = int(np.argmin(np.abs(a)))
        fig.add_trace(go.Scatter(x=a, y=L, mode="lines", line=dict(color=couleur, width=2.5),
                                 name=f"{nom}(θ* + α d)", showlegend=(j == 0),
                                 hovertemplate=f"α = %{{x:.2f}}<br>{nom} = %{{y:.4f}}<extra></extra>"),
                      row=1, col=j + 1)
        fig.add_trace(go.Scatter(x=[a[i0]], y=[L[i0]], mode="markers",
                                 marker=dict(color=couleur, size=10),
                                 name="θ* (α = 0)", showlegend=(j == 0),
                                 hovertemplate=f"θ* : {nom} = %{{y:.4f}}<extra></extra>"),
                      row=1, col=j + 1)
        if quelle == "test":
            k = int(np.argmin(L))
            fig.add_trace(go.Scatter(x=[a[k]], y=[L[k]], mode="markers",
                                     marker=dict(color=couleur, size=11, symbol="diamond-open",
                                                 line=dict(width=2)),
                                     name="minimum de L_test sur la coupe", showlegend=(j == 0),
                                     hovertemplate="min : α = %{x:.2f}, %{y:.4f}<extra></extra>"),
                          row=1, col=j + 1)
    fig.update_xaxes(title_text="α")
    fig.update_yaxes(type="log" if log_y else "linear")
    fig.update_yaxes(title_text=f"{nom}" + (" (log)" if log_y else ""), row=1, col=1)
    titre = "d'entraînement" if quelle == "train" else "de test"
    fig.update_layout(title=f"Loss {titre} autour de chaque minimum : {nom}(θ*_B + α d)",
                      template="plotly_white", width=max(450, 300 * len(Bs)), height=420,
                      legend=dict(orientation="h", y=-0.25))
    return fig


def _plot_superposee(courbes, quelle, log_y=True):
    """Superpose les coupes de toutes les tailles de batch (une couleur par B) pour une
    seule loss ("train" ou "test"), légende des B à droite du graphique."""
    nom = "L_train" if quelle == "train" else "L_test"
    titre = "d'entraînement" if quelle == "train" else "de test"
    fig = go.Figure()
    for j, B in enumerate(courbes):
        c = courbes[B]
        fig.add_trace(go.Scatter(x=c["alphas"], y=c[quelle], mode="lines",
                                 line=dict(color=COULEURS[j % len(COULEURS)], width=2.5),
                                 name=f"B = {B}",
                                 hovertemplate=f"B = {B}<br>α = %{{x:.2f}}<br>{nom} = %{{y:.4f}}<extra></extra>"))
    fig.update_xaxes(title_text="α")
    fig.update_yaxes(type="log" if log_y else "linear",
                     title_text=f"{nom}(θ*_B + α d)" + (" (log)" if log_y else ""))
    fig.update_layout(title=f"Loss {titre} selon la taille de batch (même direction, T fixé)",
                      template="plotly_white", width=850, height=450,
                      legend=dict(title="taille de batch", orientation="v",
                                  x=1.02, xanchor="left", y=1, yanchor="top"))
    return fig


def plot_loss_superposee(courbes, log_y=True):
    """Superpose les coupes de la loss d'entraînement L_train(θ*_B + α d) de toutes les
    tailles de batch sur un même graphique (une couleur par B, légende à droite).

    inputs :
        courbes (dict) : sortie de loss_alpha_batch_sizes
        log_y   (bool) : ordonnée en échelle log
    output :
        fig (go.Figure) : figure Plotly
    """
    return _plot_superposee(courbes, "train", log_y=log_y)


def plot_loss_superposee_test(courbes, log_y=True):
    """Superpose les coupes de la loss de test L_test(θ*_B + α d) de toutes les
    tailles de batch sur un même graphique (une couleur par B, légende à droite).

    inputs :
        courbes (dict) : sortie de loss_alpha_batch_sizes
        log_y   (bool) : ordonnée en échelle log
    output :
        fig (go.Figure) : figure Plotly
    """
    return _plot_superposee(courbes, "test", log_y=log_y)


# =====================================================================
# 4. Platitude du minimum : Hessienne de la loss d'entraînement
# =====================================================================

def _hvp(model, X, y, v):
    """Produit Hessienne-vecteur H v, où H est la Hessienne de L_train par rapport à
    tous les poids (calcul exact par double rétropropagation, sans former H).

    inputs :
        model (nn.Module)            : réseau
        X, y  (torch.Tensor)         : données sur lesquelles on calcule la loss
        v     (list de torch.Tensor) : vecteur, découpé comme les paramètres
    output :
        Hv (list de torch.Tensor) : produit H v, découpé comme les paramètres
    """
    params = list(model.parameters())
    loss = nn.CrossEntropyLoss()(model(X), y)
    grads = torch.autograd.grad(loss, params, create_graph=True)       # gradient de L_train
    produit = sum((g * vi).sum() for g, vi in zip(grads, v))           # (grad L)^T v
    Hv = torch.autograd.grad(produit, params)                          # gradient de (grad L)^T v = H v
    return [h.detach() for h in Hv]


def hessian_lambda_max(model, X, y, n_iter=30, seed=0):
    """Plus grande valeur propre lambda_max de la Hessienne de L_train et son vecteur
    propre v_max, par la méthode de la puissance itérée : v <- H v / ||H v||,
    puis lambda_max = v^T H v (avec ||v|| = 1).

    inputs :
        model  (nn.Module)    : réseau entraîné (theta*)
        X, y   (torch.Tensor) : données d'entraînement
        n_iter (int)          : nombre d'itérations
        seed   (int)          : graine du vecteur initial
    output :
        lam   (float)                : estimation de lambda_max
        v_max (list de torch.Tensor) : vecteur propre associé, de norme 1
    """
    g = torch.Generator().manual_seed(seed)
    v = [torch.randn(p.shape, generator=g) for p in model.parameters()]
    lam = 0.0
    for _ in range(n_iter):
        norme = math.sqrt(sum((vi * vi).sum().item() for vi in v))
        v = [vi / norme for vi in v]
        Hv = _hvp(model, X, y, v)
        lam = sum((hi * vi).sum().item() for hi, vi in zip(Hv, v))
        v_max = v
        v = Hv
    return lam, v_max


def hessian_trace(model, X, y, n_samples=20, seed=0):
    """Trace de la Hessienne de L_train par l'estimateur de Hutchinson :
    tr(H) = E[v^T H v], avec v à composantes +1 ou -1 tirées au hasard.

    inputs :
        model     (nn.Module)    : réseau entraîné (theta*)
        X, y      (torch.Tensor) : données d'entraînement
        n_samples (int)          : nombre de vecteurs aléatoires v
        seed      (int)          : graine
    output :
        tr (float) : estimation de tr(H)
    """
    g = torch.Generator().manual_seed(seed)
    total = 0.0
    for _ in range(n_samples):
        v = [torch.randint(0, 2, p.shape, generator=g).float() * 2 - 1 for p in model.parameters()]
        Hv = _hvp(model, X, y, v)
        total = total + sum((hi * vi).sum().item() for hi, vi in zip(Hv, v))
    return total / n_samples


def courbure_batch_sizes(resultats, Bs, X_train, y_train, X_test, y_test,
                         alphas=None, n_iter=30, n_samples=20):
    """Pour chaque taille de batch de Bs : lambda_max et tr(H) de la Hessienne de L_train
    en theta*_B, et la coupe L_train(theta*_B + alpha v_max) le long de la direction de plus
    forte courbure (alpha est alors une distance, car ||v_max|| = 1). Affiche un tableau.

    inputs :
        resultats (dict)  : sortie de entraine_batch_sizes
        Bs        (list)  : tailles de batch à analyser (par exemple [32, 10000])
        X_train, y_train, X_test, y_test (torch.Tensor) : données
        alphas    (array) : valeurs de alpha pour la coupe (par défaut linspace(-2, 2, 41))
        n_iter    (int)   : itérations de la puissance itérée
        n_samples (int)   : vecteurs de Hutchinson
    output :
        courbure (dict) : courbure[B] = {"lambda_max", "trace", "coupe" (sortie de loss_alpha),
                          "train_loss", "test_loss", "train_acc", "test_acc"}
    """
    if alphas is None:
        alphas = np.linspace(-2, 2, 41)
    courbure = {}
    for B in Bs:
        r = resultats[B]
        model = r["model"]
        lam, v_max = hessian_lambda_max(model, X_train, y_train, n_iter=n_iter)
        tr = hessian_trace(model, X_train, y_train, n_samples=n_samples)
        coupe = loss_alpha(model, v_max, alphas, X_train, y_train, X_test, y_test)
        courbure[B] = {"lambda_max": lam, "trace": tr, "coupe": coupe,
                       "train_loss": r["train_loss"], "test_loss": r["test_loss"],
                       "train_acc": r["train_acc"], "test_acc": r["test_acc"]}

    print(f"{'B':>6} | {'λ_max':>7} | {'tr(H)':>8} | {'L_train':>8} | {'L_test':>8} | "
          f"{'L_test − L_train':>16} | {'acc test':>8}")
    for B, c in courbure.items():
        print(f"{B:6d} | {c['lambda_max']:7.3f} | {c['trace']:8.2f} | {c['train_loss']:8.4f} | "
              f"{c['test_loss']:8.4f} | {c['test_loss'] - c['train_loss']:16.4f} | {c['test_acc']:8.2%}")
    return courbure


def plot_courbure(courbure, log_y=False):
    """Compare la courbure des minima de plusieurs tailles de batch :
    à gauche lambda_max et tr(H) (barres), à droite la coupe L_train(theta* + alpha v_max)
    pour chaque B, avec en pointillés l'approximation de Taylor
    L_train(theta*) + 1/2 lambda_max alpha^2 (parabole d'autant plus fermée que lambda_max est grand).

    inputs :
        courbure (dict) : sortie de courbure_batch_sizes
        log_y    (bool) : ordonnée de la coupe en échelle log
    output :
        fig (go.Figure) : figure Plotly
    """
    Bs = list(courbure)
    fig = make_subplots(rows=1, cols=3, column_widths=[0.2, 0.2, 0.6],
                        subplot_titles=("λ_max (plus forte courbure)", "tr(H) (courbure totale)",
                                        "L_train(θ*_B + α v_max) et ½ λ_max α²"))
    for j, B in enumerate(Bs):
        c = courbure[B]
        couleur = COUL_TRAIN if j == 0 else COUL_TEST if len(Bs) == 2 else COULEURS[j % len(COULEURS)]
        fig.add_trace(go.Bar(x=[f"B = {B}"], y=[c["lambda_max"]], marker_color=couleur,
                             text=[f"{c['lambda_max']:.2f}"], textposition="outside",
                             showlegend=False), row=1, col=1)
        fig.add_trace(go.Bar(x=[f"B = {B}"], y=[c["trace"]], marker_color=couleur,
                             text=[f"{c['trace']:.1f}"], textposition="outside",
                             showlegend=False), row=1, col=2)
        a = c["coupe"]["alphas"]
        L = c["coupe"]["train"]
        L0 = L[int(np.argmin(np.abs(a)))]
        fig.add_trace(go.Scatter(x=a, y=L, mode="lines", line=dict(color=couleur, width=2.5),
                                 name=f"B = {B} : L_train (λ_max ≈ {c['lambda_max']:.2f})",
                                 hovertemplate="α = %{x:.2f}<br>L_train = %{y:.4f}<extra></extra>"),
                      row=1, col=3)
        fig.add_trace(go.Scatter(x=a, y=L0 + 0.5 * c["lambda_max"] * a ** 2, mode="lines",
                                 line=dict(color=couleur, width=1.5, dash="dot"),
                                 name=f"B = {B} : Taylor ½ λ_max α²",
                                 hovertemplate="α = %{x:.2f}<br>Taylor = %{y:.4f}<extra></extra>"),
                      row=1, col=3)
    fig.update_xaxes(title_text="α   (θ = θ* + α v_max, ||v_max|| = 1)", row=1, col=3)
    fig.update_yaxes(title_text="loss d'entraînement" + (" (log)" if log_y else ""),
                     type="log" if log_y else "linear", row=1, col=3)
    fig.update_layout(title="Courbure du minimum selon la taille de batch (Hessienne de L_train)",
                      template="plotly_white", width=1200, height=450,
                      legend=dict(orientation="h", y=-0.25))
    return fig


# =====================================================================
# 5. Platitude en fonction de la taille de batch : lambda_max, tr(H) et largeur w
# =====================================================================

def _intervalle_tolerable(a, L, E_tol):
    """Bornes alpha_- < 0 < alpha_+ de l'intervalle connexe autour de alpha = 0 où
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


def platitude_batch_sizes(resultats, courbes, X_train, y_train, E_tol=0.05,
                          courbure=None, n_iter=30, n_samples=20):
    """Trois mesures de platitude du minimum theta*_B pour chaque taille de batch :
    - lambda_max et tr(H) de la Hessienne de L_train (petits = minimum plat) ;
    - la largeur w = alpha_+ - alpha_- de l'intervalle autour de alpha = 0 où
      L_train(theta*_B + alpha d) <= E_tol, le long de la direction d de la partie 3
      (grande = minimum plat). Affiche un tableau.

    inputs :
        resultats (dict)  : sortie de entraine_batch_sizes
        courbes   (dict)  : sortie de loss_alpha_batch_sizes (coupes le long de d)
        X_train, y_train (torch.Tensor) : données d'entraînement
        E_tol     (float) : erreur d'entraînement tolérable (la même pour tous les B)
        courbure  (dict)  : sortie de courbure_batch_sizes, pour ne pas recalculer
                            lambda_max et tr(H) des B déjà traités (optionnel)
        n_iter    (int)   : itérations de la puissance itérée
        n_samples (int)   : vecteurs de Hutchinson
    output :
        platitude (dict) : platitude[B] = {"lambda_max", "trace", "alpha_moins",
                           "alpha_plus", "largeur", "bord"}
    """
    platitude = {}
    for B in courbes:
        if courbure is not None and B in courbure:
            lam, tr = courbure[B]["lambda_max"], courbure[B]["trace"]
        else:
            model = resultats[B]["model"]
            lam, _ = hessian_lambda_max(model, X_train, y_train, n_iter=n_iter)
            tr = hessian_trace(model, X_train, y_train, n_samples=n_samples)
        c = courbes[B]
        am, ap, bm, bp = _intervalle_tolerable(np.asarray(c["alphas"]), np.asarray(c["train"]), E_tol)
        platitude[B] = {"lambda_max": lam, "trace": tr, "alpha_moins": am, "alpha_plus": ap,
                        "largeur": ap - am, "bord": bm or bp}

    print(f"E_tol = {E_tol}")
    print(f"{'B':>6} | {'λ_max':>7} | {'tr(H)':>8} | {'α−':>7} | {'α+':>7} | {'w = α+ − α−':>11}")
    for B, p in platitude.items():
        note = "  (bord de la grille atteint : w sous-estimée)" if p["bord"] else ""
        print(f"{B:6d} | {p['lambda_max']:7.3f} | {p['trace']:8.2f} | {p['alpha_moins']:7.3f} | "
              f"{p['alpha_plus']:7.3f} | {p['largeur']:11.3f}{note}")
    return platitude


def plot_platitude_B(platitude, E_tol=None):
    """Trace les trois mesures de platitude en fonction de la taille de batch B
    (abscisse en échelle log), sur trois graphiques : lambda_max, tr(H) et
    w = alpha_+ - alpha_-.

    inputs :
        platitude (dict)  : sortie de platitude_batch_sizes
        E_tol     (float) : erreur tolérable utilisée pour w (affichée dans le titre)
    output :
        fig (go.Figure) : figure Plotly
    """
    Bs = list(platitude)
    titre_w = "w = α+ − α−" + (f" (E_tol = {E_tol})" if E_tol is not None else "")
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.08,
                        subplot_titles=("λ_max  (petit = plat)", "tr(H)  (petit = plat)",
                                        titre_w + "  (grand = plat)"))
    mesures = [("lambda_max", "λ_max", COUL_TRAIN), ("trace", "tr(H)", COUL_TEST),
               ("largeur", "w", COULEURS[1])]
    for col, (cle, nom, couleur) in enumerate(mesures, start=1):
        y = [platitude[B][cle] for B in Bs]
        symboles = ["triangle-up" if (cle == "largeur" and platitude[B]["bord"]) else "circle"
                    for B in Bs]
        fig.add_trace(go.Scatter(x=Bs, y=y, mode="lines+markers",
                                 line=dict(color=couleur, width=2.5),
                                 marker=dict(size=10, symbol=symboles),
                                 name=nom, showlegend=False,
                                 hovertemplate=f"B = %{{x}}<br>{nom} = %{{y:.3f}}<extra></extra>"),
                      row=1, col=col)
        fig.update_yaxes(title_text=nom, row=1, col=col)
    fig.update_xaxes(title_text="taille de batch B", type="log", tickvals=Bs,
                     ticktext=[str(B) for B in Bs])
    fig.update_layout(title="Platitude du minimum θ*_B en fonction de la taille de batch (T fixé)",
                      template="plotly_white", width=1250, height=430)
    return fig
