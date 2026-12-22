"""Méthode de l'article : réseau à 3 couches entraîné avec la perte MIL ranking (Eq. 6)."""
import numpy as np
import torch
from torch import nn


def reseau(d):
    return nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Dropout(0.6),
                         nn.Linear(512, 32), nn.Dropout(0.6),
                         nn.Linear(32, 1), nn.Sigmoid())


def perte_mil(sa, sn, lam1, lam2):
    """sa, sn : scores (batch, 32) des vidéos anormales / normales."""
    A, B = sa.max(1).values, sn.max(1).values
    hinge = torch.relu(1 - A[:, None] + B[None, :]).mean()          # toutes les paires du batch
    regularite = ((sa[:, :-1] - sa[:, 1:]) ** 2).sum(1).mean()      # le score varie doucement
    parcimonie = sa.sum(1).mean()                                   # une anomalie est courte
    return hinge + lam1 * regularite + lam2 * parcimonie


def entrainer_mlp(Xa, Xn, lam1=8e-5, lam2=8e-5, iters=3000, lot=30, lr=1e-3, l2=1e-3, graine=0):
    torch.manual_seed(graine)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xa, Xn = torch.from_numpy(Xa).to(dev), torch.from_numpy(Xn).to(dev)
    net = reseau(Xa.shape[2]).to(dev)
    opt = torch.optim.Adagrad(net.parameters(), lr=lr, weight_decay=l2)
    for _ in range(iters):
        ia = torch.randperm(len(Xa))[:lot].to(dev)
        i_n = torch.randperm(len(Xn))[:lot].to(dev)
        s = net(torch.cat([Xa[ia], Xn[i_n]])).squeeze(-1)
        perte = perte_mil(s[:len(ia)], s[len(ia):], lam1, lam2)
        opt.zero_grad()
        perte.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def scores_mlp(net, X):
    dev = next(net.parameters()).device
    return np.concatenate([net(torch.from_numpy(x).to(dev)).squeeze(-1).cpu().numpy()
                           for x in np.array_split(X, max(1, len(X) // 64))])
