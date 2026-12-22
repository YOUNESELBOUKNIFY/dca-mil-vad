import numpy as np
import pytest
import torch

from vad.data import Donnees, charger_ucf, creer_synthetique
from vad.dca import Probleme, dca, qp_simplexe
from vad.evaluation import auc_frames, vers_frames
from vad.mlp import perte_mil


@pytest.fixture
def pb():
    rng = np.random.default_rng(0)
    Xa, Xn = rng.normal(size=(9, 32, 6)), rng.normal(size=(7, 32, 6))
    Xa[:, 5:8] += 0.8
    return Probleme(Xa.astype(np.float32), Xn.astype(np.float32), lam1=1e-2, lam2=1e-2, mu=1e-2)


def F_naive(pb, w):
    """F écrite mot pour mot depuis la formule, avec une boucle sur toutes les paires."""
    sa, sn = pb.Xa.astype(float) @ w, pb.Xn.astype(float) @ w
    h = np.mean([max(0, 1 - a.max() + n.max()) for a in sa for n in sn])
    reg = np.mean([sum((s[i] - s[i + 1]) ** 2 for i in range(31)) for s in sa])
    parc = np.mean([np.maximum(s, 0).sum() for s in sa])
    return h + 1e-2 * reg + 1e-2 * parc + 0.5e-2 * w @ w


def test_F_egale_la_formule(pb):
    rng = np.random.default_rng(1)
    for _ in range(5):
        w = rng.normal(size=6)
        assert pb.F(w) == pytest.approx(F_naive(pb, w), rel=1e-5)


def test_gradient(pb):
    w, e = np.random.default_rng(2).normal(size=6), 1e-6
    num = [(F_naive(pb, w + e * v) - F_naive(pb, w - e * v)) / (2 * e) for v in np.eye(6)]
    assert np.allclose(pb.gradient_F(w, pb.scores(w)), num, atol=1e-3)


def test_le_modele_convexe_majore_F(pb):
    """F_k(w) >= F(w) partout, avec égalité en w_k : c'est ce qui garantit la descente de DCA."""
    rng = np.random.default_rng(3)
    wk = rng.normal(size=6)
    xs = pb.scores(wk)["xa"]
    for w in [wk, *rng.normal(size=(20, 6))]:
        s = pb.scores(w)
        Fk = pb.hinge(xs @ w, s["B"])[0] + s["pos"] + pb.lisse(w)
        assert Fk >= pb.F(w, s) - 1e-6
        if w is wk:
            assert Fk == pytest.approx(pb.F(w, s), abs=1e-5)


def test_dca_descend(pb):
    _, h = dca(pb)
    F = [x[2] for x in h]
    assert all(b <= a + 1e-7 for a, b in zip(F, F[1:]))
    assert F[-1] < F[0]


def test_qp():
    rng = np.random.default_rng(4)
    M = rng.normal(size=(5, 8))
    H, b = M @ M.T, rng.normal(size=5)
    a = qp_simplexe(H, b, np.eye(5)[0].copy(), tol=1e-10)
    f = lambda z: 0.5 * z @ H @ z - b @ z
    assert a.sum() == pytest.approx(1) and (a >= 0).all()
    assert all(f(a) <= f(z) + 1e-9 for z in rng.dirichlet(np.ones(5), 2000))


def test_perte_mlp():
    sa, sn = torch.rand(3, 32), torch.rand(4, 32)
    att = np.mean([max(0, 1 - float(a.max()) + float(n.max())) for a in sa for n in sn])
    assert float(perte_mil(sa, sn, 0, 0)) == pytest.approx(att, rel=1e-5)


def test_auc():
    S = np.zeros((2, 32))
    S[0, 8:16] = 1
    d = Donnees(None, None, None, ["a", "n"], [325, 320], [[(8 * 10 + 1, 16 * 10)], []])
    assert vers_frames(S[0], 325).shape == (325,)
    assert auc_frames(S, d) > 0.95
    assert auc_frames(1 - S, d) < 0.05


def test_format_des_fichiers(tmp_path):
    creer_synthetique(tmp_path, n_train=4, n_test=3, d=5)
    with open(tmp_path / "train_normal.txt", "a") as f:
        f.write("Norm/tr0.mp4\n")                                     # doublon, comme dans la vraie liste
    d = charger_ucf(tmp_path)
    assert d.Xa.shape == (4, 32, 10) and d.Xn.shape == (4, 32, 10) and d.Xt.shape == (6, 32, 10)
    assert [len(i) for i in d.intervalles] == [1, 1, 1, 0, 0, 0]
