"""Évaluation au niveau des frames"""
import numpy as np
from sklearn.metrics import roc_auc_score

from .data import N_SEG


def vers_frames(scores, n_frames):
    """Étale les 32 scores d'une vidéo sur ses frames (blocs de 16 frames)."""
    pas = np.round(np.linspace(0, n_frames // 16, N_SEG + 1)).astype(int) * 16
    out = np.empty(n_frames)
    for j in range(N_SEG):
        out[pas[j]:pas[j + 1]] = scores[j]
    out[pas[-1]:] = scores[-1]        # les dernières frames (< 16) prennent le dernier score
    return out


def verite(n_frames, intervalles):
    gt = np.zeros(n_frames, dtype=np.int8)
    for d, f in intervalles:
        gt[max(d - 1, 0):min(f, n_frames)] = 1
    return gt


def auc_frames(S, donnees):
    """AUC ROC GLOBALE : toutes les frames de test sont mises ensemble """
    s = np.concatenate([vers_frames(S[i], n) for i, n in enumerate(donnees.n_frames)])
    y = np.concatenate([verite(n, donnees.intervalles[i]) for i, n in enumerate(donnees.n_frames)])
    return roc_auc_score(y, s)


def auc_par_paires(S, donnees, graine=0):
    """Moyenne d'AUC calculées sur des paires (vidéo anormale, vidéo normale) tirées au hasard.
    """
    a = [i for i, v in enumerate(donnees.intervalles) if v]
    n = [i for i, v in enumerate(donnees.intervalles) if not v]
    n = np.random.default_rng(graine).permutation(n)
    vals = []
    for i, j in zip(a, n):
        s = np.r_[vers_frames(S[i], donnees.n_frames[i]), vers_frames(S[j], donnees.n_frames[j])]
        y = np.r_[verite(donnees.n_frames[i], donnees.intervalles[i]), np.zeros(donnees.n_frames[j])]
        if 0 < y.sum() < len(y):
            vals.append(roc_auc_score(y, s))
    return float(np.mean(vals))


def auc_videos(Sa, Sn):
    """AUC au niveau vidéo (score max). N'utilise que les étiquettes de vidéo : sert à la validation."""
    s = np.r_[Sa.max(1), Sn.max(1)]
    return roc_auc_score(np.r_[np.ones(len(Sa)), np.zeros(len(Sn))], s)
