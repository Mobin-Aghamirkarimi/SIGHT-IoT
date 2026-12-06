"""gefit.py - channel models fitted to a loss pattern x_t = 1 - d_t (Section VII, real links).

bernoulli_fit   p = mean(x); 1 parameter.
gilbert_fit     first-order Markov chain on x (closed form): P(loss | delivery), P(loss | loss); the log-likelihood is
                log p(x_1), p the Bernoulli estimate, plus the transition terms; 2 parameters.
ge_fit_em       Gilbert-Elliott channel by EM (Baum-Welch): two hidden states G and B, Bernoulli erasures e_G, e_B,
                transitions p_GB, p_BG; the initial distribution is free, updated from the posterior of slot 1 and not
                counted as a parameter; 4 parameters.  Eight starts p_GB in {0.01, 0.1} x p_BG in {0.05, 0.5} x
                (e_G, e_B) in {(0.05, 0.9), (0.3, 0.95)} (p_GB major, then p_BG, then (e_G, e_B)), each with the
                stationary distribution of its start parameters as initial distribution; at most 500 iterations;
                stop when the log-likelihood gain is below 1e-7 |loglik|; parameters clipped to [1e-6, 1 - 1e-6]
                after each M-step; after convergence the state with the larger erasure probability is labelled B;
                the best start is the one with the highest final log-likelihood (ties: the earlier start).
The forward and backward passes are the scaled recursions of Baum-Welch, evaluated in blocks of slots so that the
starts and the blocks are processed together (the result is that of the slot-by-slot recursion up to rounding).
"""
import itertools
import math
from fractions import Fraction

import numpy as np
from scipy.special import xlogy

import paths

CLIP = 1e-6
MAX_ITER = 500
REL_TOL = 1e-7
STARTS = [dict(p_gb=a, p_bg=b, e_g=eg, e_b=eb)
          for a, b, (eg, eb) in itertools.product((0.01, 0.1), (0.05, 0.5), ((0.05, 0.9), (0.3, 0.95)))]
MEMORYLESS_POINTS = 15.0


def _x(d):
    return 1 - np.asarray(d, bool).astype(int)


def bic(k, n, loglik):
    return k * math.log(n) - 2 * loglik


def bernoulli_fit(d):
    x = _x(d)
    p = float(x.mean())
    ll = float(xlogy(x.sum(), p) + xlogy(len(x) - x.sum(), 1 - p))
    return dict(p=p, loglik=ll, k=1, bic=bic(1, len(x), ll))


def gilbert_fit(d):
    x = _x(d)
    prev, cur = x[:-1], x[1:]
    n_dl = int(((prev == 0) & (cur == 1)).sum())
    n_dd = int(((prev == 0) & (cur == 0)).sum())
    n_ll = int(((prev == 1) & (cur == 1)).sum())
    n_ld = int(((prev == 1) & (cur == 0)).sum())
    p_ld = n_dl / (n_dl + n_dd) if n_dl + n_dd else float("nan")      # P(loss | delivery)
    p_ll = n_ll / (n_ll + n_ld) if n_ll + n_ld else float("nan")      # P(loss | loss)
    p = float(x.mean())
    ll = float(math.log(p if x[0] else 1 - p) + xlogy(n_dl, p_ld) + xlogy(n_dd, 1 - p_ld) + xlogy(n_ll, p_ll)
               + xlogy(n_ld, 1 - p_ll))
    return dict(p_loss_after_delivery=p_ld, p_loss_after_loss=p_ll, stationary_loss=p_ld / (1 - p_ll + p_ld),
                mean_loss_run=1 / (1 - p_ll), loglik=ll, k=2, bic=bic(2, len(x), ll))


# ----------------------------------------------------------------------------- scaled forward-backward
def _prefix(v0, M, block):
    """Scaled products v_t = v0 M_1 ... M_t for t = 0..L, for every start.  v0: (S, 2); M: (S, L, 2, 2).
    Returns (V, logc): V (S, L+1, 2) normalised to sum 1, logc (S, L+1) with v_t = exp(logc_t) V_t."""
    S, L = M.shape[0], M.shape[1]
    nb = -(-L // block)
    pad = nb * block - L
    if pad:
        M = np.concatenate([M, np.broadcast_to(np.eye(2), (S, pad, 2, 2))], axis=1)
    Mb = M.reshape(S, nb, block, 2, 2)
    # products of every block (normalised by the largest entry; log of the scale kept)
    T = np.broadcast_to(np.eye(2), (S, nb, 2, 2)).copy()
    logT = np.zeros((S, nb))
    for j in range(block):
        T = T @ Mb[:, :, j]
        m = T.max(axis=(2, 3))
        T /= m[..., None, None]
        logT += np.log(m)
    # vectors at the start of every block (sequential over blocks)
    starts = np.empty((S, nb, 2))
    logs = np.empty((S, nb))
    v, lv = v0 / v0.sum(axis=1, keepdims=True), np.log(v0.sum(axis=1))
    for b in range(nb):
        starts[:, b], logs[:, b] = v, lv
        w = np.einsum("si,sij->sj", v, T[:, b])
        sw = w.sum(axis=1)
        v, lv = w / sw[:, None], lv + logT[:, b] + np.log(sw)
    # vectors inside the blocks (sequential within blocks, all blocks together)
    V = np.empty((S, nb, block, 2))
    logc = np.empty((S, nb, block))
    v, lv = starts, logs
    for j in range(block):
        w = np.einsum("sbi,sbij->sbj", v, Mb[:, :, j])
        sw = w.sum(axis=2)
        v, lv = w / sw[..., None], lv + np.log(sw)
        V[:, :, j], logc[:, :, j] = v, lv
    V = np.concatenate([(v0 / v0.sum(axis=1, keepdims=True))[:, None], V.reshape(S, nb * block, 2)[:, :L]], axis=1)
    logc = np.concatenate([np.log(v0.sum(axis=1))[:, None], logc.reshape(S, nb * block)[:, :L]], axis=1)
    return V, logc


def _emissions(x, e):
    """b_t(state) = P(x_t | state) for every start: (S, n, 2); e: (S, 2) erasure probabilities of states 0, 1."""
    return np.where(x[None, :, None] == 1, e[:, None, :], 1 - e[:, None, :])


def e_step(x, pi, A, e, block=None):
    """Posterior state probabilities and expected transitions for every start (scaled forward-backward).
    pi (S, 2); A (S, 2, 2) row-stochastic; e (S, 2).  Returns (loglik (S,), gamma (S, n, 2), xi sum (S, 2, 2))."""
    n = len(x)
    block = block or max(16, int(math.sqrt(n)))
    b = _emissions(x, e)
    M = A[:, None] * b[:, 1:, None, :]                      # M_t = A diag(b_t), t = 2..n
    alpha, logc = _prefix(pi * b[:, 0], M, block)
    loglik = logc[:, -1]
    Mr = np.swapaxes(M[:, ::-1], 2, 3)                      # beta_{n-k} = (M_{n-k+1} ... M_n 1)
    beta_r, _ = _prefix(np.ones_like(pi), Mr, block)
    beta = beta_r[:, ::-1]
    g = alpha * beta
    gamma = g / g.sum(axis=2, keepdims=True)
    xi = alpha[:, :-1, :, None] * M * beta[:, 1:, None, :]
    xi /= xi.sum(axis=(2, 3), keepdims=True)
    return loglik, gamma, xi.sum(axis=1)


def loglik(d, p_gb, p_bg, e_g, e_b, pi=None):
    """Log-likelihood of the Gilbert-Elliott channel (default initial distribution: stationary)."""
    x = _x(d)
    pi = np.array([[p_bg, p_gb]]) / (p_gb + p_bg) if pi is None else np.asarray(pi, float)[None]
    A = np.array([[[1 - p_gb, p_gb], [p_bg, 1 - p_bg]]])
    ll, _, _ = e_step(x, pi, A, np.array([[e_g, e_b]]))
    return float(ll[0])


def ge_fit_em(d, starts=STARTS, max_iter=MAX_ITER, rel_tol=REL_TOL):
    x = _x(d)
    n = len(x)
    S = len(starts)
    p_gb = np.array([s["p_gb"] for s in starts], float)
    p_bg = np.array([s["p_bg"] for s in starts], float)
    e = np.array([[s["e_g"], s["e_b"]] for s in starts], float)
    pi = np.column_stack([p_bg, p_gb]) / (p_gb + p_bg)[:, None]
    A = np.stack([np.column_stack([1 - p_gb, p_gb]), np.column_stack([p_bg, 1 - p_bg])], axis=1)
    ll, gamma, xis = e_step(x, pi, A, e)
    active = np.ones(S, bool)
    iters = np.zeros(S, int)
    for _ in range(max_iter):
        a = np.flatnonzero(active)                          # only the starts that have not converged
        pi_n = gamma[a, 0]
        A_n = xis[a] / xis[a].sum(axis=2, keepdims=True)
        e_n = (gamma[a] * x[None, :, None]).sum(axis=1) / gamma[a].sum(axis=1)
        A_n = np.clip(A_n, CLIP, 1 - CLIP)
        A_n[:, 0, 0], A_n[:, 1, 1] = 1 - A_n[:, 0, 1], 1 - A_n[:, 1, 0]
        e_n = np.clip(e_n, CLIP, 1 - CLIP)
        ll_n, gamma_n, xis_n = e_step(x, pi_n, A_n, e_n)
        gain = ll_n - ll[a]
        pi[a], A[a], e[a], ll[a], gamma[a], xis[a] = pi_n, A_n, e_n, ll_n, gamma_n, xis_n
        iters[a] += 1
        active[a[gain < rel_tol * np.abs(ll_n)]] = False
        if not active.any():
            break
    fits = []
    for s in range(S):
        eg, eb, pgb, pbg, p0 = e[s, 0], e[s, 1], A[s, 0, 1], A[s, 1, 0], pi[s]
        if eg > eb:                                         # label B = the state with the larger erasure probability
            eg, eb, pgb, pbg, p0 = eb, eg, pbg, pgb, p0[::-1]
        fits.append(dict(p_gb=float(pgb), p_bg=float(pbg), e_g=float(eg), e_b=float(eb), pi_b0=float(p0[1]),
                         loglik=float(ll[s]), iterations=int(iters[s]), converged=bool(not active[s])))
    best = int(np.argmax([f["loglik"] for f in fits]))       # first maximum = the earlier start
    f = dict(fits[best], start=best, k=4, bic=bic(4, n, fits[best]["loglik"]), starts=fits)
    pi_b = f["p_gb"] / (f["p_gb"] + f["p_bg"])
    f.update(stationary_loss=f["e_g"] + pi_b * (f["e_b"] - f["e_g"]), mean_bad_sojourn=1 / f["p_bg"])
    return f


# ----------------------------------------------------------------------------- classification against the grid
def memoryless(p_loss_after_loss, p_loss_after_delivery):
    """Near the memoryless family iff P(loss | loss) - P(loss | delivery) < 15 points (rates as fractions)."""
    return bool(100 * (p_loss_after_loss - p_loss_after_delivery) < MEMORYLESS_POINTS)


def exact(v):
    """A loss as an exact fraction: a Fraction is kept (e.g. lost slots / slots); a float is read as its shortest
    decimal representation, as the cell losses (0.05, 0.10, ...) are written."""
    return v if isinstance(v, Fraction) else Fraction(repr(float(v)))


def nearest_cell(loss, is_memoryless, ell_hat=None, lb_hat=None, e_b_hat=None, cells=None):
    """Nearest sweep cell: a memoryless link -> the family-M cell with the nearest loss, the distance taken in exact
    rational arithmetic so that an exact tie (a loss midway between two cell losses, e.g. 19,908 lost of 37,920 slots
    between 0.45 and 0.60) is recognised and goes to the lower loss; otherwise the family-O or family-P cell minimising
    ((ell - ell_c) / 0.90)^2 + ((log10 L_B - log10 L_c) / 2)^2 + ((e_B - e_B,c) / 0.38495)^2 (ties: the earlier cell in
    the cell order).  cells: ids allowed (default: all)."""
    pool = [paths.CELLS[c] for c in (cells or paths.CHANNEL_IDS)]
    if is_memoryless:
        m = sorted((c for c in pool if c["family"] == "M"), key=lambda c: c["ell"])
        x = exact(loss)
        return m[first_min([abs(x - exact(c["ell"])) for c in m])]["id"]
    op = sorted((c for c in pool if c["family"] in ("O", "P")), key=lambda c: c["order"])
    dist = [((ell_hat - c["ell"]) / 0.90) ** 2 + ((math.log10(lb_hat) - math.log10(c["lb"])) / 2) ** 2
            + ((e_b_hat - c["e_b"]) / 0.38495) ** 2 for c in op]
    return op[first_min(dist)]["id"]


def first_min(values):
    """Index of the first smallest value (ties: the earlier one)."""
    best = 0
    for i, v in enumerate(values):
        if v < values[best]:
            best = i
    return best


def outside_grid(loss, is_memoryless, lb_hat):
    return dict(outside_grid=bool(loss > 0.95), sojourn_outside_grid=bool((not is_memoryless) and lb_hat > 100))
