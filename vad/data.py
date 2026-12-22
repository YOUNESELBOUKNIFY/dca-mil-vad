"""Chargement des caractéristiques (32 segments par vidéo) et données synthétiques de test."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

N_SEG = 32


@dataclass
class Donnees:
    Xa: np.ndarray        # vidéos anormales d'entraînement (Na, 32, D)
    Xn: np.ndarray        # vidéos normales d'entraînement  (Nn, 32, D)
    Xt: np.ndarray        # vidéos de test                  (Nt, 32, D)
    noms: list            # noms des vidéos de test
    n_frames: list        # nombre de frames de chaque vidéo de test
    intervalles: list     # [(début, fin), ...] des anomalies ; liste vide si vidéo normale


def _lignes(chemin):
    return [l.strip() for l in Path(chemin).read_text().splitlines() if l.strip()]


def _charger(racine, noms, flux):
    blocs = []
    for nom in noms:
        x = np.concatenate([np.load(racine / d / f"{nom}.npy") for d in flux], axis=1)
        if x.shape[0] != N_SEG:
            raise ValueError(f"{nom} : {x.shape[0]} segments au lieu de {N_SEG}")
        blocs.append(x.astype(np.float32))
    X = np.stack(blocs)
    # Normalisation l2 de chaque segment, comme dans l'article.
    return X / np.maximum(np.linalg.norm(X, axis=2, keepdims=True), 1e-8)


def charger_ucf(racine, flux=("all_rgbs", "all_flows")):
    racine = Path(racine)
    # La liste normale contient des doublons : dict.fromkeys les retire en gardant l'ordre.
    train_a = list(dict.fromkeys(_lignes(racine / "train_anomaly.txt")))
    train_n = list(dict.fromkeys(_lignes(racine / "train_normal.txt")))

    noms, n_frames, intervalles = [], [], []
    for l in _lignes(racine / "test_anomalyv2.txt"):
        nom, n, bornes = l.split("|")
        b = [int(v) for v in bornes.strip(" []").split(",")]
        noms.append(nom)
        n_frames.append(int(n))
        intervalles.append(list(zip(b[::2], b[1::2])))
    for l in _lignes(racine / "test_normalv2.txt"):
        nom, n = l.split()[:2]
        noms.append(nom)
        n_frames.append(int(n))
        intervalles.append([])

    fuite = set(noms) & set(train_a + train_n)
    if fuite:
        raise ValueError(f"{len(fuite)} vidéos à la fois en entraînement et en test")
    return Donnees(_charger(racine, train_a, flux), _charger(racine, train_n, flux),
                   _charger(racine, noms, flux), noms, n_frames, intervalles)


def creer_synthetique(racine, n_train=120, n_test=40, d=48, force=1.0, graine=0):
    """Écrit un petit jeu ARTIFICIEL au même format que UCF-Crime.

    Il sert uniquement à vérifier que le code tourne : ses scores ne disent rien
    sur la vidéosurveillance réelle.
    """
    rng = np.random.default_rng(graine)
    racine = Path(racine)
    base = rng.normal(size=(2, d)) * 1.5
    signal = rng.normal(size=(2, d))
    signal *= force / np.linalg.norm(signal, axis=1, keepdims=True)

    def video(nom, anormale):
        # Bruit corrélé dans le temps + décalage propre à la "caméra".
        bruit = rng.normal(size=(2, N_SEG, d))
        for t in range(1, N_SEG):
            bruit[:, t] = 0.6 * bruit[:, t - 1] + 0.8 * bruit[:, t]
        x = base[:, None] + 0.5 * rng.normal(size=(2, 1, d)) + bruit
        n_frames = int(rng.integers(40, 300)) * 16
        bornes = None
        if anormale:
            lon = int(rng.integers(2, 8))
            deb = int(rng.integers(0, N_SEG - lon))
            x[:, deb:deb + lon] += 2 * signal[:, None]
            pas = np.round(np.linspace(0, n_frames // 16, N_SEG + 1)).astype(int) * 16
            bornes = [int(pas[deb]) + 1, int(pas[deb + lon])]
        for i, flux in enumerate(("all_rgbs", "all_flows")):
            p = racine / flux / f"{nom}.npy"
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, x[i].astype(np.float32))
        return n_frames, bornes

    tr_a = [f"Anom/tr{i}.mp4" for i in range(n_train)]
    tr_n = [f"Norm/tr{i}.mp4" for i in range(n_train)]
    for nom in tr_a:
        video(nom, True)
    for nom in tr_n:
        video(nom, False)
    te_a, te_n = [], []
    for i in range(n_test):
        n, b = video(f"Anom/te{i}.mp4", True)
        te_a.append(f"Anom/te{i}.mp4|{n}|{b}")
        n, _ = video(f"Norm/te{i}.mp4", False)
        te_n.append(f"Norm/te{i}.mp4 {n} -1")
    for f, l in (("train_anomaly.txt", tr_a), ("train_normal.txt", tr_n),
                 ("test_anomalyv2.txt", te_a), ("test_normalv2.txt", te_n)):
        (racine / f).write_text("\n".join(l) + "\n")
