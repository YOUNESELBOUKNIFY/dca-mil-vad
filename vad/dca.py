import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve


class Probleme:
    """Calcule F et ses sous-gradients. `passes` compte les parcours complets des données."""

    def __init__(self, Xa, Xn, lam1=8e-5, lam2=8e-5, mu=1e-3):
        self.Xa, self.Xn, self.lam2 = Xa, Xn, lam2
        self.Na, self.Nn, self.D = len(Xa), len(Xn), Xa.shape[2]
        self.passes = 0
        diff = (Xa[:, :-1] - Xa[:, 1:]).reshape(-1, self.D).astype(np.float64)
        # Terme quadratique 1/2 w'Qw = mu/2 |w|^2 + lam1 * régularité
        self.Q = mu * np.eye(self.D) + 2 * lam1 / self.Na * (diff.T @ diff)

    def scores(self, w):
        """Un passage sur les données : scores max, segments correspondants, parcimonie."""
        self.passes += 1
        w = w.astype(np.float32)
        sa, sn = self.Xa @ w, self.Xn @ w
        ia, i_n = sa.argmax(1), sn.argmax(1)
        ra, rn = np.arange(self.Na), np.arange(self.Nn)
        c = self.lam2 / self.Na
        return dict(A=sa[ra, ia].astype(float), xa=self.Xa[ra, ia].astype(float),
                    B=sn[rn, i_n].astype(float), xn=self.Xn[rn, i_n],
                    pos=c * np.maximum(sa, 0).sum(dtype=float),
                    g_pos=c * ((sa > 0).astype(np.float32).ravel() @ self.Xa.reshape(-1, self.D)))

    def hinge(self, A, B):
        """moy_{a,n} max(0, 1 - A_a + B_n) et le poids de chaque vidéo dans le sous-gradient.

        Un tri évite la boucle sur les Na x Nn paires.
        """
        T = 1 + B
        ea = self.Nn - np.searchsorted(np.sort(T), A, side="right")   # nb de n avec T_n > A_a
        en = np.searchsorted(np.sort(A), T, side="left")              # nb de a avec A_a < T_n
        Z = self.Na * self.Nn
        return (en @ T - ea @ A) / Z, ea / Z, en / Z

    def lisse(self, w):
        return 0.5 * w @ self.Q @ w

    def F(self, w, s=None):
        s = self.scores(w) if s is None else s
        return self.hinge(s["A"], s["B"])[0] + s["pos"] + self.lisse(w)

    def gradient_F(self, w, s):
        _, ea, en = self.hinge(s["A"], s["B"])
        return en @ s["xn"] - ea @ s["xa"] + s["g_pos"] + self.Q @ w

    def point_de_depart(self):
        """Direction (moyenne anormale - moyenne normale), avec l'échelle qui minimise F."""
        d = self.Xa.mean((0, 1), dtype=np.float64) - self.Xn.mean((0, 1), dtype=np.float64)
        d /= np.linalg.norm(d)
        return min((e * d for e in 2.0 ** np.arange(-2, 8)), key=self.F)


def qp_simplexe(H, b, alpha, tol, max_iter=20000):
    """min 1/2 a'Ha - b'a  avec a >= 0 et somme(a) = 1, en échangeant deux coordonnées (type SMO)."""
    g, diag = H @ alpha - b, np.diag(H)
    for _ in range(max_iter):
        i = int(g.argmin())
        ecart = np.where(alpha > 0, g - g[i], 0.0)
        if ecart.max() < tol:
            break
        courb = np.maximum(diag[i] + diag - 2 * H[i], 1e-14)
        j = int((ecart ** 2 / courb).argmax())
        pas = min(ecart[j] / courb[j], alpha[j])
        alpha[i] += pas
        alpha[j] = 0.0 if pas >= alpha[j] else alpha[j] - pas
        g += pas * (H[i] - H[j])
    return alpha


def dca(pb, w0=None, tol=1e-4, max_iter=50, max_plans=300, verbeux=False):
    """Retourne w et l'historique [(passes, secondes, F)]."""
    t0, p0 = time.time(), pb.passes
    fact = cho_factor(pb.Q)
    w = pb.point_de_depart() if w0 is None else w0.copy()
    s = pb.scores(w)
    Fw = pb.F(w, s)
    hist = [(pb.passes - p0, time.time() - t0, Fw)]
    # Un plan = une tangente. On garde séparément le poids de chaque vidéo anormale (E) : quand les
    # segments x_a* changent, le plan se met à jour et reste une borne inférieure valide.
    E, Pn, b = np.empty((0, pb.Na)), np.empty((0, pb.D)), np.empty(0)
    alpha, usage = np.empty(0), np.empty(0)

    for k in range(max_iter):
        xs = s["xa"]                                                 # étape 1 : segments x_a*
        P = Pn - E @ xs
        V = cho_solve(fact, P.T).T
        K = P @ V.T
        best = (Fw, w, s)                                            # F_k(w_k) = F(w_k)
        u, su = w, s
        for _ in range(max_plans):                                   # étape 2 : problème convexe
            h, ea, en = pb.hinge(xs @ u, su["B"])
            val = h + su["pos"] + pb.lisse(u)
            if val < best[0]:
                best = (val, u, su)
            pn = en @ su["xn"] + su["g_pos"]
            p = pn - ea @ xs
            v = cho_solve(fact, p)
            col = P @ v
            K = np.block([[K, col[:, None]], [col[None, :], np.array([[p @ v]])]])
            E, Pn, P, V = np.vstack([E, ea]), np.vstack([Pn, pn]), np.vstack([P, p]), np.vstack([V, v])
            b = np.append(b, ea.sum())                               # constante : proportion de paires actives
            alpha = np.append(alpha, 0.0 if len(alpha) else 1.0)
            usage = np.append(usage, 0)
            alpha = qp_simplexe(K, b, alpha, tol=0.01 * tol)
            u = -(alpha @ V)
            borne = b @ alpha - 0.5 * alpha @ K @ alpha              # borne inférieure de min F_k (dualité)
            if best[0] - borne <= max(tol / 2, 0.1 * (Fw - best[0])):
                break
            su = pb.scores(u)
        _, w_new, s = best
        F_new = pb.F(w_new, s)
        hist.append((pb.passes - p0, time.time() - t0, F_new))
        if verbeux:
            print(f"  DCA {k + 1:2d} | F = {F_new:.5f} | {pb.passes - p0} passes | "
                  f"{len(b)} plans | {time.time() - t0:.1f} s", flush=True)
        fini = Fw - F_new <= tol
        w, Fw = w_new, F_new
        if fini:
            break
        # Oublier les plans inutilisés pendant 3 itérations DCA.
        usage = np.where(alpha > 0, 0, usage + 1)
        garde = usage < 3
        E, Pn, b, alpha, usage = E[garde], Pn[garde], b[garde], alpha[garde], usage[garde]
    return w, hist


def adagrad(pb, lr, passes=300, w0=None):
    """Référence : descente de sous-gradient Adagrad """
    t0, p0 = time.time(), pb.passes
    w = pb.point_de_depart() if w0 is None else w0.copy()
    acc, best_F, best_w, hist = np.zeros(pb.D), np.inf, w, []
    while pb.passes - p0 < passes:
        s = pb.scores(w)
        Fw = pb.F(w, s)
        if Fw < best_F:
            best_F, best_w = Fw, w.copy()
        hist.append((pb.passes - p0, time.time() - t0, best_F))
        g = pb.gradient_F(w, s)
        acc += g * g
        w = w - lr * g / (np.sqrt(acc) + 1e-10)
    return best_w, hist
