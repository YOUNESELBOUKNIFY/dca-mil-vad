import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vad.data import charger_ucf, creer_synthetique
from vad.dca import Probleme, adagrad, dca
from vad.evaluation import auc_frames, auc_par_paires, auc_videos, verite, vers_frames
from vad.mlp import entrainer_mlp, scores_mlp

GRILLE_MU = (1e-1, 3e-2, 1e-2, 3e-3)
GRILLE_LR = (0.01, 0.1, 1.0, 10.0)
BLEU, ORANGE, ENCRE, GRIS = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#cccccc", "xtick.color": GRIS, "ytick.color": GRIS,
                     "axes.labelcolor": GRIS, "text.color": ENCRE})


def lin(w, X):
    return X @ w.astype(np.float32)


def choisir_mu(d, graine=0):
    rng = np.random.default_rng(graine)
    pa, pn = rng.permutation(len(d.Xa)), rng.permutation(len(d.Xn))
    ka, kn = len(pa) // 5, len(pn) // 5
    aucs = {}
    for mu in GRILLE_MU:
        w, _ = dca(Probleme(d.Xa[pa[ka:]], d.Xn[pn[kn:]], mu=mu))
        aucs[mu] = auc_videos(lin(w, d.Xa[pa[:ka]]), lin(w, d.Xn[pn[:kn]]))
        print(f"  mu = {mu:g} : AUC vidéo en validation = {aucs[mu]:.4f}", flush=True)
    mu = max(aucs, key=aucs.get)
    if mu in (GRILLE_MU[0], GRILLE_MU[-1]):
        print(f"  Remarque : mu = {mu:g} est au bord de la grille, une grille plus large peut faire mieux.")
    return mu, aucs


def fig_convergence(h_dca, h_ada, chemin, titre):
    fig, ax = plt.subplots(figsize=(7.5, 4.3), layout="constrained")
    for lr, h in h_ada.items():
        x, _, y = zip(*h)
        ax.plot(x, y, color="#b5b5b5", lw=1.5)
    x, _, y = zip(*h_dca)
    ax.step(x, y, where="post", color=BLEU, lw=2)
    ax.plot(x, y, "o", color=BLEU, ms=5)
    fin = max(h_dca[-1][0], max(h[-1][0] for h in h_ada.values()))
    # Étiquettes à droite, écartées pour ne pas se chevaucher.
    etiq = sorted([(h[-1][2], f"Adagrad, taux {lr:g}", GRIS) for lr, h in h_ada.items()]
                  + [(h_dca[-1][2], "DCA (sans taux à régler)", BLEU)])
    bas, haut = ax.get_ylim()
    ecart, prec = 0.055 * (haut - bas), -np.inf
    for v, t, c in etiq:
        prec = max(v, prec + ecart)
        ax.annotate(t, (fin * 1.02, prec), color=c, va="center", fontsize=9, annotation_clip=False)
    ax.set_xlim(0, fin)
    ax.set_xlabel("Passages complets sur les données")
    ax.set_ylabel("Fonction objectif F (plus bas = mieux)")
    ax.set_title(titre, loc="left", fontsize=11)
    ax.grid(axis="y", color="#eeeeee")
    fig.savefig(chemin, dpi=160)
    plt.close(fig)


def fig_scores(S, d, chemin, titre):
    """Score par frame sur 2 vidéos anormales et 1 normale tirées au hasard (pas choisies à la main)."""
    rng = np.random.default_rng(0)
    a = [i for i, v in enumerate(d.intervalles) if v]
    n = [i for i, v in enumerate(d.intervalles) if not v]
    idx = [*rng.choice(a, 2, replace=False), rng.choice(n)]
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 6), sharey=True, layout="constrained")
    for ax, i in zip(axes, idx):
        nf = d.n_frames[i]
        ax.fill_between(np.arange(nf), 0, 1, where=verite(nf, d.intervalles[i]) > 0, step="mid",
                        transform=ax.get_xaxis_transform(), color=ORANGE, alpha=0.25, lw=0)
        ax.plot(vers_frames(S[i], nf), color=BLEU, lw=2)
        ax.set_title(Path(d.noms[i]).stem + ("" if d.intervalles[i] else " (normale)"), loc="left", fontsize=9)
        ax.set_xlim(0, nf)
        ax.set_ylabel("Score")
    axes[-1].set_xlabel("Frame  (zone orange : anomalie annotée)")
    fig.suptitle(titre, x=0.01, ha="left", fontsize=11)
    fig.savefig(chemin, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/ucf")
    p.add_argument("--synthetique", action="store_true")
    p.add_argument("--iters-mlp", type=int, default=3000)
    p.add_argument("--graines", type=int, default=3)
    p.add_argument("--passes", type=int, default=300, help="budget d'Adagrad (parcours complets)")
    a = p.parse_args()
    sortie = Path("resultats_synthetiques" if a.synthetique else "resultats")
    sortie.mkdir(exist_ok=True)
    if a.synthetique:
        a.data = "data/synthetique"
        creer_synthetique(a.data)
    note = "DONNÉES ARTIFICIELLES - " if a.synthetique else ""

    d = charger_ucf(a.data)
    print(f"Entraînement : {len(d.Xa)} anormales, {len(d.Xn)} normales | test : {len(d.Xt)} | D = {d.Xa.shape[2]}")
    lignes = []

    def noter(nom, scores, secondes, F=None):
        g = [100 * auc_frames(S, d) for S in scores]
        q = [100 * auc_par_paires(S, d) for S in scores]
        lignes.append(dict(methode=nom, auc=float(np.mean(g)), ecart_type=float(np.std(g)), n=len(g),
                           auc_paires=float(np.mean(q)), F=None if F is None else float(F), secondes=float(secondes)))
        print(f"  {nom} : AUC frames = {np.mean(g):.2f}", flush=True)

    print("\n1) (MLP)")
    for nom, lam in (("MLP , sans contraintes", 0.0), ("MLP , avec contraintes", 8e-5)):
        t, S = time.time(), []
        for g in range(a.graines):
            S.append(scores_mlp(entrainer_mlp(d.Xa, d.Xn, lam, lam, iters=a.iters_mlp, graine=g), d.Xt))
        noter(nom, S, (time.time() - t) / a.graines)

    print("\n2) Choix de mu (validation)")
    mu, val = choisir_mu(d)

    print(f"\n3) Modèle linéaire, mu = {mu:g} : DCA contre Adagrad")
    pb = Probleme(d.Xa, d.Xn, mu=mu)
    w_dca, h_dca = dca(pb, verbeux=True)
    ada = {lr: adagrad(pb, lr, a.passes) for lr in GRILLE_LR}
    lr = min(ada, key=lambda l: ada[l][1][-1][2])
    noter(f"Linéaire, Adagrad (meilleur taux : {lr:g})", [lin(ada[lr][0], d.Xt)], ada[lr][1][-1][1], ada[lr][1][-1][2])
    S_dca = lin(w_dca, d.Xt)
    noter("Linéaire, DCA (ajout)", [S_dca], h_dca[-1][1], h_dca[-1][2])

    fig_convergence(h_dca, {l: r[1] for l, r in ada.items()}, sortie / "convergence.png",
                    note + "Convergence sur la même fonction objectif")
    fig_scores(S_dca, d, sortie / "scores.png", note + "Scores d'anomalie du modèle DCA")

    md = [f"# {note}Résultats", "",
          "| Méthode | AUC frames (%) | AUC par paires (%) | F finale | Temps (s) |", "|---|---|---|---|---|"]
    for l in lignes:
        et = f" ± {l['ecart_type']:.2f}" if l["n"] > 1 else ""
        md.append(f"| {l['methode']} | {l['auc']:.2f}{et} | {l['auc_paires']:.2f} | "
                  f"{'-' if l['F'] is None else format(l['F'], '.4f')} | {l['secondes']:.1f} |")
    md += ["", f"mu = {mu:g}, choisi sur la validation. MLP : moyenne ± écart-type sur {a.graines} graines.",
           "Seule l'AUC frames ."]
    (sortie / "resultats.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    json.dump(dict(mu=mu, validation={str(k): float(v) for k, v in val.items()}, resultats=lignes,
                   adagrad_F={str(l): float(r[1][-1][2]) for l, r in ada.items()}),
              open(sortie / "resultats.json", "w"), indent=2)
    print("\n" + "\n".join(md) + f"\n\nFichiers écrits dans {sortie}/")


if __name__ == "__main__":
    main()
