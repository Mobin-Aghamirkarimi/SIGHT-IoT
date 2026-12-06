"""Estimator of the study (steps 1-9), strata, episodes, delivered-only retrieval,
token and the Markov-form gate of condition C6.

The numerical core (trees, margins, variances, belief, pairs, isotonic map) was checked row for row against
a second implementation written independently from the same written specification: strata, r, g and flags
are identical on all pool slots of both regimes (tests/test_reference_rows.py, tests/reference/).
"""
import numpy as np
from scipy.special import erf
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from config import H_GRID, F_GRID, M_MAX, K_NEIGHBOURS


def derive(series, d):
    """Held value, age, last-delivery index from the true series and the delivery indicator."""
    n = series.n
    x = series.df[series.signals].to_numpy(float)
    y = (series.df[series.actuators].to_numpy() == "ON").astype(int)
    U = np.where(d, np.arange(n), -1)
    U = np.maximum.accumulate(U)                 # last delivery at or before t (-1: none yet)
    Uc = np.maximum(U, 0)
    k = np.where(U >= 0, np.arange(n) - U, 0).astype(int)
    xh = x[Uc]                                   # value held at the gateway
    return dict(series=series, n=n, kb_n=series.kb_n, d=np.asarray(d, bool), x=x, xh=xh, y=y, U=U, Uc=Uc, k=k)


def strata(s):
    """F delivered; V held and true actuator vector equal to the one at the last delivery; S held and
    different (end-point comparison)."""
    changed = np.any(s["y"] != s["y"][s["Uc"]], axis=1)
    return np.where(s["d"], "F", np.where(changed, "S", "V"))


def episodes(k_pool):
    """Outage episode id per pool slot (maximal run of k > 0 inside the pool; -1 for delivered)."""
    held = k_pool > 0
    start = held & ~np.r_[False, held[:-1]]
    eid = np.cumsum(start) - 1
    return np.where(held, eid, -1)


def fit_trees(s, mask_rows, depth=2):
    X = s["x"][mask_rows]
    trees = []
    for a in range(s["y"].shape[1]):
        t = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, random_state=0)
        t.fit(X, s["y"][mask_rows, a])
        trees.append(t)
    return trees


def tree_predict(trees, X):
    return np.column_stack([t.predict(X) for t in trees]).astype(int)


def select_depth(s, kb_mask):
    """Depth rule for the second dataset: depth in {2,3,4} by accuracy on the last 20% of delivered KB rows,
    smallest depth within one standard error of the best.  Accuracy = whole actuator vector
    correct; trees for the test are fitted on the first 80% of delivered KB rows; the final trees are
    refitted on all delivered KB rows at the chosen depth.  No pool row is read."""
    idx = np.flatnonzero(kb_mask)
    cut = int(len(idx) * 0.8)
    tr = np.zeros(s["n"], bool)
    tr[idx[:cut]] = True
    te = idx[cut:]
    acc = {}
    for dep in (2, 3, 4):
        trees = fit_trees(s, tr, dep)
        acc[dep] = float(np.all(tree_predict(trees, s["x"][te]) == s["y"][te], axis=1).mean())
    best = max(acc.values())
    se = np.sqrt(best * (1 - best) / len(te))
    chosen = min(dep for dep in acc if acc[dep] >= best - se)
    return chosen, dict(accuracy=acc, n_test=int(len(te)), se_best=float(se))


def leaf_boxes(tree):
    t = tree.tree_
    nf = t.n_features
    lo = np.full((t.node_count, nf), -np.inf)
    hi = np.full((t.node_count, nf), np.inf)
    stack = [0]
    while stack:
        nd = stack.pop()
        l, r = t.children_left[nd], t.children_right[nd]
        if l == -1:
            continue
        j, thr = t.feature[nd], t.threshold[nd]
        lo[l], hi[l] = lo[nd].copy(), hi[nd].copy()
        lo[r], hi[r] = lo[nd].copy(), hi[nd].copy()
        hi[l, j] = min(hi[l, j], thr)
        lo[r, j] = max(lo[r, j], thr)
        stack += [l, r]
    return lo, hi


def margins(trees, X):
    eps = np.empty((len(X), len(trees), X.shape[1]))
    for a, tr in enumerate(trees):
        lo, hi = leaf_boxes(tr)
        leaf = tr.apply(X)
        eps[:, a, :] = np.minimum(X - lo[leaf], hi[leaf] - X)
    return eps


def global_var(s):
    idx = np.flatnonzero(s["d"][:s["kb_n"]])
    dx = s["x"][idx[1:]] - s["x"][idx[:-1]]
    gap = (idx[1:] - idx[:-1])[:, None]
    return (dx ** 2 / gap).mean(axis=0), len(idx) - 1


def local_var(s, sg2, h):
    lam = 2.0 ** (-1.0 / h)
    n = s["n"]
    S = np.empty((n, s["x"].shape[1]))
    cur = sg2.copy()
    prev = -1
    d, x = s["d"], s["x"]
    for t in range(n):
        if d[t]:
            if prev >= 0:
                cur = lam * cur + (1 - lam) * (x[t] - x[prev]) ** 2 / (t - prev)
            prev = t
        S[t] = cur
    return S


def raw_belief(eps, s2, k):
    k = np.asarray(k, float)
    kk = np.where(k >= 1, k, 1.0)
    z = eps / np.sqrt(2.0 * s2 * kk[:, None])[:, None, :]
    e = erf(z)
    pa = np.prod(e, axis=2)
    r = 1.0 - np.prod(pa, axis=1)
    ra = 1.0 - pa
    r = np.where(k >= 1, r, 0.0)
    ra = np.where((k >= 1)[:, None], ra, 0.0)
    return r, ra


def kb_pairs(s):
    kb_n = s["kb_n"]
    d = s["d"][:kb_n]
    I, M = [], []
    idx = np.flatnonzero(d)
    for m in range(1, M_MAX + 1):
        ok = idx[(idx + m < kb_n)]
        ok = ok[d[ok + m]]
        I.append(ok)
        M.append(np.full(len(ok), m))
    return np.concatenate(I), np.concatenate(M)


def build_estimator(s, depth=2):
    n, kb_n = s["n"], s["kb_n"]
    kb_mask = np.zeros(n, bool)
    kb_mask[:kb_n] = s["d"][:kb_n]
    depth_info = None
    if depth == "select":
        depth, depth_info = select_depth(s, kb_mask)
    trees = fit_trees(s, kb_mask, depth)
    sg2, n_pairs_g = global_var(s)
    eps = margins(trees, s["xh"])
    dec = tree_predict(trees, s["x"])
    I, M = kb_pairs(s)
    outcome = np.any(dec[I + M] != dec[I], axis=1).astype(int)
    cand = []
    for h in H_GRID:
        Sloc = local_var(s, sg2, h)
        for f in F_GRID:
            s2 = np.maximum(Sloc, f * sg2 + 1e-12)
            r_pairs, _ = raw_belief(eps[I], s2[I], M)
            cand.append(dict(h=h, f=f, self_auc=float(roc_auc_score(outcome, r_pairs))))
    best = sorted(cand, key=lambda c: (c["self_auc"], c["h"], c["f"]))[-1]
    h, f = best["h"], best["f"]
    Sloc = local_var(s, sg2, h)
    s2 = np.maximum(Sloc, f * sg2 + 1e-12)
    r_pairs, _ = raw_belief(eps[I], s2[I], M)
    iso = IsotonicRegression(increasing=True, y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(r_pairs, outcome)
    r, ra = raw_belief(eps, s2, s["k"])
    g = iso.predict(r)
    g = np.where(s["k"] >= 1, g, 0.0)
    return dict(trees=trees, depth=depth, depth_info=depth_info, sg2=sg2, dec=dec, cand=cand, h=h, f=f,
                r=r, ra=ra, g=g, iso=iso, n_pairs=len(I), pair_rate=float(outcome.mean()),
                I=I, M=M, outcome=outcome, n_pairs_g=n_pairs_g, r_pairs=r_pairs, eps=eps)


def calibration_check(E, m_max=3, limit=0.03):
    """Specified calibration check.  On the self-labelled knowledge-base pairs with gap m <= 3 (the pairs of the
    fit): unweighted mean of g minus the unweighted outcome rate.  |difference| > 0.03 would trigger the one
    specified weighted refit; on dataset D1 the check passes and the frozen work orders stand.  No pool row is read."""
    sel = E["M"] <= m_max
    g_pairs = E["iso"].predict(E["r_pairs"][sel])
    mean_g, rate = float(g_pairs.mean()), float(E["outcome"][sel].mean())
    return dict(m_max=m_max, n_pairs=int(sel.sum()), mean_g=mean_g, outcome_rate=rate, difference=mean_g - rate,
                limit=limit, passes=bool(abs(mean_g - rate) <= limit))


def local_s2(s, E):
    """Per-signal variance in force at every slot (local variance with the selected half-life and floor)."""
    return np.maximum(local_var(s, E["sg2"], E["h"]), E["f"] * E["sg2"] + 1e-12)


E7_CAP = 1000.0                # margin of a signal that is on no tree path


def e7_features(s, E, idx, age):
    """13 features of baseline E7: age; per signal the margin of the reading (minimum over actuators of the
    distance to the leaf-box bounds, capped at E7_CAP); per signal the local variance in force."""
    mj = np.minimum(E["eps"].min(axis=1), E7_CAP)
    return np.column_stack([np.asarray(age, float), mj[idx], local_s2(s, E)[idx]])


def e7_scores(s, E):
    """Baseline E7: a logistic regression (features log1p-transformed, standardised on the pairs, C = 1) trained
    on exactly the self-labelled knowledge-base pairs on which the belief is selected and calibrated, then
    applied to every slot with its actual age.  No pool label enters the fit.  Returns the probability per slot."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    def lg(F):
        return np.log1p(np.maximum(F, 0))
    mdl = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    mdl.fit(lg(e7_features(s, E, E["I"], E["M"])), E["outcome"])
    return mdl.predict_proba(lg(e7_features(s, E, np.arange(s["n"]), s["k"])))[:, 1]


def margin_only(s, E):
    """Ablation: the belief with the age fixed to one slot (margin and local variance, no age)."""
    return raw_belief(E["eps"], local_s2(s, E), np.ones(s["n"]))[0]


def age_global_var(s, E):
    """Ablation: age and the global variance only, no margin (unit margin on every signal).  The global
    variance is a constant, so this ranks readings exactly as the age gate does."""
    n, J = s["x"].shape
    with np.errstate(divide="ignore", invalid="ignore"):
        return raw_belief(np.ones((n, 1, J)), np.broadcast_to(E["sg2"], (n, J)), s["k"])[0]


def e2_volatility(s, alpha=0.1):
    """E2 (FBS-style, "adapted from"): v0_j = mean of |dx_j| / gap over consecutive delivered
    knowledge-base pairs; at each delivery vol_j <- alpha |dx_j| / gap + (1 - alpha) vol_j, stored at the
    delivery.  Returns (vol as held at every slot, v0)."""
    d, x, n = s["d"], s["x"], s["n"]
    di = np.flatnonzero(d)
    dk = di[di < s["kb_n"]]
    v0 = (np.abs(x[dk[1:]] - x[dk[:-1]]) / (dk[1:] - dk[:-1])[:, None]).mean(axis=0)
    st = np.empty((n, x.shape[1]))
    st[:] = v0
    v = v0.copy()
    for a, b in zip(di[:-1], di[1:]):
        v = alpha * np.abs(x[b] - x[a]) / (b - a) + (1 - alpha) * v
        st[b] = v
    return st[s["Uc"]], v0


def e2_score(E, vol_held, v0, k, eps_frac=0.01, dmax=30.0):
    """delta = min_j min(dmax, m_j / max(vol_j, eps_j)), eps_j = eps_frac * v0_j; margins m_j = those of the
    belief (leaf-box bounds of the held value, minimum over actuators; a signal without a bound counts as
    dmax).  Returns (score = k / delta, native flag = k > floor(delta), delta)."""
    mj = E["eps"].min(axis=1)                         # (n, signals)
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = np.minimum(dmax, np.maximum(mj, 0.0) / np.maximum(vol_held, eps_frac * v0 + 1e-300))
    dmin = np.where(np.isfinite(mj), delta, dmax).min(axis=1)
    k = np.asarray(k, float)
    return k / np.maximum(dmin, 1e-12), k > np.floor(dmin), dmin


def token_code(dec):
    """Token = the decision bits of the on-device trees packed in one byte (bit a = actuator a)."""
    return (dec * (2 ** np.arange(dec.shape[1]))).sum(axis=1).astype(int)


def markov_gate(s, E):
    """Condition C6 (Markov form of the gate): g = iso(1 - [P^k]_{x0,x0}); P = one-step transition matrix
    of the token states from delivered gap-1 KB pairs (unseen states: identity row); isotonic map fitted
    on the step-7 pairs with the same outcome."""
    kb_n = s["kb_n"]
    tok = token_code(E["dec"])                       # token computed on the node from the true reading
    ns = 2 ** E["dec"].shape[1]
    d = s["d"][:kb_n]
    i = np.flatnonzero(d[:-1] & d[1:])
    C = np.zeros((ns, ns))
    np.add.at(C, (tok[i], tok[i + 1]), 1)
    P = np.eye(ns)
    seen = C.sum(axis=1) > 0
    P[seen] = C[seen] / C[seen].sum(axis=1, keepdims=True)
    kmax = int(max(s["k"].max(), M_MAX))
    stay = np.ones((kmax + 1, ns))
    Pk = np.eye(ns)
    for kk in range(1, kmax + 1):
        Pk = Pk @ P
        stay[kk] = np.diag(Pk)
    I, M = E["I"], E["M"]
    sc_pairs = 1.0 - stay[M, tok[I]]
    iso = IsotonicRegression(increasing=True, y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(sc_pairs, E["outcome"])
    held_tok = tok[s["Uc"]]
    score = 1.0 - stay[s["k"], held_tok]
    g = np.where(s["k"] >= 1, iso.predict(score), 0.0)
    return dict(P=P, n_gap1_pairs=int(len(i)), states_seen=int(seen.sum()), score=score, g=g, held_token=held_tok,
                self_auc=float(roc_auc_score(E["outcome"], sc_pairs)))


def build_kb(s, rows=None):
    """Delivered-only knowledge base and retrieval: KB rows = delivered slots of
    the first 60%, de-duplicated on the core columns (first occurrence kept), StandardScaler fitted on the
    de-duplicated KB, Euclidean distance, query = held value.  Ties: stable order by
    (distance rounded to 1e-9, knowledge-base slot index).  rows: slots to query (default: the pool)."""
    series, kb_n = s["series"], s["kb_n"]
    kb = series.df.iloc[:kb_n]
    kb = kb[s["d"][:kb_n]]
    n_raw = len(kb)
    kb = kb.drop_duplicates(subset=series.signals, keep="first")
    kb_slot = kb.index.to_numpy()
    sc = StandardScaler()
    Xkb = sc.fit_transform(kb[series.signals].to_numpy(float))
    if rows is None:
        rows = np.arange(kb_n, s["n"])
    q = sc.transform(s["xh"][rows])
    ind = np.empty((len(rows), K_NEIGHBOURS), int)
    tie = np.zeros(len(rows), bool)
    kb2 = (Xkb ** 2).sum(axis=1)
    for a in range(0, len(rows), 1024):
        qq = q[a:a + 1024]
        d2 = (qq ** 2).sum(axis=1)[:, None] - 2.0 * qq @ Xkb.T + kb2[None, :]
        dist = np.round(np.sqrt(np.maximum(d2, 0.0)), 9)
        order = np.lexsort((np.broadcast_to(kb_slot, dist.shape), dist), axis=1)[:, :K_NEIGHBOURS + 1]
        ind[a:a + 1024] = order[:, :K_NEIGHBOURS]
        dd = np.take_along_axis(dist, order, axis=1)
        tie[a:a + 1024] = dd[:, K_NEIGHBOURS - 1] == dd[:, K_NEIGHBOURS]
    ykb = (kb[series.actuators].to_numpy() == "ON").astype(int)
    votes = ykb[ind].sum(axis=1)
    return dict(n_raw=n_raw, n_dedup=len(kb), kb_slot=kb_slot, kb_x=kb[series.signals].to_numpy(float), kb_y=ykb,
                ind=ind, votes=votes, tie5=tie)
