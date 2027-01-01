"""netsu_tte.py: the time-to-event model (M1) from Netsu_11.

M1 is one gradient boosting model with GBm's settings. For each band minute and each horizon
(5, 10, 15, 20 or 30 minutes) it answers whether the event comes within that many minutes, and the
horizon is an extra input. At 30 minutes its rows are exactly the netsu_bench rows.

Within each horizon every session has the same total weight, and so do the two classes. Break soon
reads the 30-minute answer and Stop work reads the 10-minute answer, so Stop work can say how soon
and not only how likely.
"""
import os, pickle, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import netsu_core as nc, netsu_bench as nb, netsu_alerts_v2 as va
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

S = nc.SEED
FEATS = va.FEATS                                   # the 17 inputs
HORIZONS = (5, 10, 15, 20, 30)                     # minutes
STOP_H, BREAK_H = 10, 30                           # Stop work reads the 10-min output; Attention and Break soon the 30-min one
CAL_H = (STOP_H, BREAK_H)
HCOL = 'horizon'


# Rows
def horizon_labels(I, horizons=HORIZONS):
    """{h: label per band minute}: 1 if the event falls in (t, t + h], 0 if not, NaN if unknown."""
    t = I.W.tmin.values
    tend = np.maximum.reduceat(t, I.starts)[I.tc]           # last minute of each session
    ev = I.W.crosses.values.astype(bool)
    out = {}
    for h in horizons:
        y = np.where(ev, (I.mev <= h).astype(float), np.where(t + h <= tend, 0.0, np.nan))
        out[h] = y
    return out


def check_rows(I, Y):
    """At h = 30 the known rows and their labels must be the netsu_bench rows exactly."""
    k30 = ~np.isnan(Y[BREAK_H])
    assert np.array_equal(k30, I.bench), 'h = 30 rows differ from the bench rows'
    assert np.array_equal(Y[BREAK_H][I.bench], I.y[I.bench]), 'h = 30 labels differ from the bench labels'
    for a, b in zip(sorted(Y)[:-1], sorted(Y)[1:]):          # a known row stays known at a shorter horizon
        assert not (~np.isnan(Y[b]) & np.isnan(Y[a]) & I.W.crosses.values.astype(bool)).any()
    return True


def stack(I, Y, people_mask, feats=FEATS, horizons=HORIZONS):
    """Stacked (minute, horizon) rows of the people in people_mask with a known label."""
    X, y, s, hh = [], [], [], []
    for h in horizons:
        k = people_mask & ~np.isnan(Y[h])
        X.append(I.W.loc[k, feats].assign(**{HCOL: float(h)}))
        y.append(Y[h][k]); s.append(I.tc[k]); hh.append(np.full(int(k.sum()), h))
    return pd.concat(X, ignore_index=True), np.concatenate(y), np.concatenate(s), np.concatenate(hh)


def weights(y, sess, hh):
    """Within each horizon, both M1 weight rules hold exactly: every session's rows sum to the same weight, and the
    two classes have the same total weight. A row in session s gets r / (r p_s + n_s) if it is a 1 and 1 / (r p_s + n_s)
    if it is a 0 (p_s, n_s = its 1 and 0 rows at that horizon), so each session sums to 1; the single ratio r per
    horizon is found by bisection so that the 1s and the 0s add up to the same total. Scaled to mean 1 per horizon."""
    w = np.zeros(len(y))
    for h in np.unique(hh):
        k = np.flatnonzero(hh == h); yk = y[k]
        _, sk = np.unique(sess[k], return_inverse=True)
        p = np.bincount(sk, weights=(yk == 1).astype(float)); n = np.bincount(sk, weights=(yk == 0).astype(float))
        pos_total = lambda r: np.sum(r * p / (r * p + n))      # total weight of the 1s (each session sums to 1)
        half = len(p) / 2.0
        if p.sum() == 0 or n.sum() == 0:
            r = 1.0
        else:
            lo, hi = -30.0, 30.0                                 # bisection on log r
            for _ in range(200):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if pos_total(np.exp(mid)) < half else (lo, mid)
            r = float(np.exp((lo + hi) / 2))
        d = r * p[sk] + n[sk]
        wk = np.where(yk == 1, r, 1.0) / d
        w[k] = wk * len(k) / wk.sum()
    return w


def make_m1(feats=FEATS):
    mono = {f: 1 for f in feats if f in nb.MONO_UP}
    mono[HCOL] = 1                                          # a longer horizon can never be less likely
    return HistGradientBoostingClassifier(max_depth=5, learning_rate=0.1, max_iter=nb.ITERS, random_state=S,
                                          monotonic_cst=mono)


def fit_m1(I, Y, people_mask, feats=FEATS):
    X, y, s, hh = stack(I, Y, people_mask, feats)
    return make_m1(feats).fit(X, y, sample_weight=weights(y, s, hh))


def score_m1(m, I, rows, h, feats=FEATS):
    return m.predict_proba(I.W.loc[rows, feats].assign(**{HCOL: float(h)}))[:, 1]


def split_scores_m1(I, Y, folds, feats=FEATS, test_h=HORIZONS, inner_h=CAL_H):
    """As netsu_alerts_v2.split_scores, for M1: per outer fold, held-out scores for every band minute of the test
    people at each horizon in test_h, and inner out-of-fold scores for the training people at each horizon in inner_h.
    The inner split groups the same people as GBm's (GroupKFold(4) on the training bench rows, as netsu_bench)."""
    pid = I.pid_row; bidx = np.flatnonzero(I.bench); res = []
    for tr_p, te_p in folds:
        tr, te = np.isin(pid, tr_p), np.isin(pid, te_p)
        trI = bidx[tr[bidx]]
        inner = {h: np.full(len(pid), np.nan) for h in inner_h}
        for a, b in GroupKFold(4).split(trI, I.y[trI], pid[trI]):
            m = fit_m1(I, Y, np.isin(pid, np.unique(pid[trI[a]])), feats)
            ho = np.isin(pid, np.unique(pid[trI[b]]))
            for h in inner_h:
                inner[h][ho] = score_m1(m, I, ho, h, feats)
        m = fit_m1(I, Y, tr, feats)
        test = {}
        for h in test_h:
            test[h] = np.full(len(pid), np.nan); test[h][te] = score_m1(m, I, te, h, feats)
        res.append(dict(tr=tr, te=te, inner=inner, test=test))
    return res


def monotone_in_h(sc, tol=1e-12):
    """Held-out raw scores never fall as the horizon grows (the monotone rule on h)."""
    for f in sc:
        hs = sorted(f['test'])
        for a, b in zip(hs[:-1], hs[1:]):
            x, z = f['test'][a][f['te']], f['test'][b][f['te']]
            if (x > z + tol).any():
                return False
    return True


# Alert logic for M1 (netsu_alerts_v2 building blocks)
def fold_logic_m1(I, Y, sc, fam=va.PICKED):
    """Per fold: isotonic calibration per horizon on training people; the alert setting picked as Netsu_08 does
    (fewest false alarms on training people at the Break soon rule, 30-min output); Attention and Break soon cutoffs on
    the 30-min output; Stop work cutoff on the 10-min output (80% of event sessions 5+ min ahead), same alert setting."""
    out = []
    for f in sc:
        raw_in, raw_te, cal_in, cal_te = {}, {}, {}, {}
        for h in CAL_H:
            iso = va.calibrator(np.where(f['tr'], f['inner'][h], np.nan), Y[h])
            raw_in[h], raw_te[h] = f['inner'][h], f['test'][h]
            cal_in[h], cal_te[h] = va.calibrate(iso, raw_in[h]), va.calibrate(iso, raw_te[h])
        best = None
        for cfg in va.LOGIC[fam]:
            s_in = va.transform(I, fam, cfg, raw_in[BREAK_H], cal_in[BREAK_H])
            c = va.cutoff(I, s_in, f['tr'], **va.TIER_RULE['Break soon'])
            fa = va.first_alerts(I, s_in, c, f['tr']).pipe(lambda a: a[~a.crosses].fired.mean())
            if best is None or fa < best[0] - 1e-12:
                best = (fa, cfg, c, s_in)
        _, cfg, c, s30_in = best
        s30_te = va.transform(I, fam, cfg, raw_te[BREAK_H], cal_te[BREAK_H])
        s10_in = va.transform(I, fam, cfg, raw_in[STOP_H], cal_in[STOP_H])
        s10_te = va.transform(I, fam, cfg, raw_te[STOP_H], cal_te[STOP_H])
        out.append(dict(tr=f['tr'], te=f['te'], cfg=cfg, cut_break=c, s_in=s30_in, s_te=s30_te, s10_in=s10_in, s10_te=s10_te,
                        cut_att=va.cutoff(I, s30_in, f['tr'], **va.TIER_RULE['Attention']),
                        cut_stop=va.cutoff(I, s10_in, f['tr'], **va.TIER_RULE['Stop work'])))
    return out


def band_m1(I, parts):
    """Tier each minute for every person, scored while held out: Stop work if the 10-min output is at or above its
    cutoff, else Break soon / Attention from the 30-min output (Attention cutoff never above Break soon, as design A)."""
    tier = np.zeros(len(I.tc), int); cuts = []
    for p in parts:
        c = {'Attention': min(p['cut_att'], p['cut_break']), 'Break soon': p['cut_break'], 'Stop work': p['cut_stop']}
        s30 = np.nan_to_num(p['s_te'], nan=-np.inf); s10 = np.nan_to_num(p['s10_te'], nan=-np.inf)
        t = np.where(s30 >= c['Attention'], 1, 0)
        t = np.where(s30 >= c['Break soon'], 2, t)
        t = np.where(s10 >= c['Stop work'], 3, t)
        tier[p['te']] = t[p['te']]; cuts.append(c)
    return tier, cuts


# Stop work counts (primary number)
def stop_detail(I, tier, h=10):
    """Stop work switching on (from a lower tier, after the hold) per session; first Stop work lead per event session."""
    held = va.hold(I, tier, h); on3 = held >= 3
    on = on3 & (va._prev(I, on3.astype(int)) == 0)
    n3 = np.bincount(I.tc, weights=on.astype(float), minlength=I.n)
    lead3, f3 = va._first_lead(I, tier >= 3, I.mev)
    ev, nev = I.crosses, ~I.crosses
    hrs = I.minutes / 60
    near = nev & (I.kind == va.NEAR)
    return dict(onsets=n3, hours=hrs,
                per_hour=float(n3[nev].sum() / hrs[nev].sum()),
                per_shift_near=float(va.SHIFT_H * n3[near].sum() / hrs[near].sum()),
                five_plus=float(np.mean(f3[ev] & (lead3[ev] >= 5))),
                median_lead=float(np.median(lead3[ev][f3[ev]])) if f3[ev].any() else np.nan,
                within10=float(np.mean(f3[ev] & (lead3[ev] <= 10))),
                lead=lead3, fired=f3)


def boot_rate(n_a, n_base, hours, pid, sel, level=0.99, n=2000):
    """Paired person bootstrap (the netsu_bench.boot_vs loop and seed): change in switch-ons per hour (a minus base)
    over the sessions in sel. People are resampled over every person of the split; a person's sessions come along
    with their hours. Returns (low, high) of the central `level` range, in switch-ons per hour."""
    d = (np.asarray(n_a, float) - np.asarray(n_base, float))[sel]; hh = np.asarray(hours, float)[sel]; p = np.asarray(pid)[sel]
    ppl = np.unique(pid); rng = np.random.default_rng(S); idx = {q: np.flatnonzero(p == q) for q in ppl}; out = []
    for _ in range(n):
        k = np.concatenate([idx[q] for q in rng.choice(ppl, len(ppl))])
        if len(k):
            out.append(d[k].sum() / hh[k].sum())
    q = (1 - level) / 2 * 100
    lo, hi = np.percentile(out, [q, 100 - q])
    return float(lo), float(hi)


# Bench maths on a score (= netsu_bench.evaluate)
def bench_eval(T, I, sc, get):
    """netsu_bench.evaluate, line for line, from scores already made on every band minute. get(fold) -> (inner, test)
    arrays over band minutes. With GBm's or B4's netsu_alerts_v2 scores this gives exactly netsu_bench.evaluate
    (checked in the notebook)."""
    b = I.bench
    pid, y = T.pid.values, T.y.values
    oof = np.full(len(T), np.nan); al = []; on = np.zeros(len(T), bool)
    for f in sc:
        inner_w, test_w = get(f)
        tr, te = f['tr'][b], f['te'][b]
        inner = np.where(tr, inner_w[b], np.nan)
        thr = nb.choose_cutoff(T, np.nan_to_num(inner, nan=-np.inf), tr)
        oof[te] = test_w[b][te]
        on[te] = oof[te] >= thr
        al.append(nb.first_alerts(T, np.nan_to_num(oof, nan=-np.inf), thr, te))
    tested = ~np.isnan(oof)
    a = pd.concat(al, ignore_index=True)
    r = {'AUROC': roc_auc_score(y[tested], oof[tested]), **nb.summarise(a),
         'Time on alert, sessions without event': on[tested & ~T.crosses.values.astype(bool)].mean()}
    am = nb.first_alerts(T, np.nan_to_num(oof, nan=-np.inf), nb.choose_cutoff(T, np.nan_to_num(oof, nan=-np.inf), tested), tested)
    r['False alarms (matched 80%)'] = am[~am.crosses].fired.mean()
    return dict(metrics=r, oof=oof, alerts=a, matched=am)


def boot_range(a, base, level=0.95, what='fa', sel=None, n=2000):
    """Copy of netsu_screen.boot_range: paired person bootstrap with the netsu_bench.boot_vs seed and loop.
    what='fa': change in the share of sessions without an event that got an alert; what='warned': change in the share
    of event sessions warned 15+ min ahead. sel: optional mask over base's rows. Returns (low, high) as fractions.
    At level 0.95 with what='fa' the text equals netsu_bench.boot_vs (checked in the notebook)."""
    a = a.set_index('trial').loc[base.trial]
    if what == 'fa':
        ok = ~base.crosses.values.astype(bool)
        d = a.fired.values.astype(int) - base.fired.values.astype(int)
    elif what == 'warned':
        ok = base.crosses.values.astype(bool)
        d = (a.lead.values >= 15).astype(int) - (base.lead.values >= 15).astype(int)
    else:
        raise ValueError(what)
    if sel is not None:
        ok = ok & np.asarray(sel, bool)
    d = d[ok]; pid = base.pid.values[ok]
    ppl = np.unique(base.pid); rng = np.random.default_rng(S); idx = {p: np.flatnonzero(pid == p) for p in ppl}; out = []
    for _ in range(n):
        k = np.concatenate([idx[p] for p in rng.choice(ppl, len(ppl))])
        if len(k):
            out.append(d[k].mean())
    q = (1 - level) / 2 * 100
    lo, hi = np.percentile(out, [q, 100 - q])
    return float(lo), float(hi)


def fmt_pts(r):
    return f'{r[0] * 100:+.0f} to {r[1] * 100:+.0f} pts'


def fmt_rate(r):
    return f'{r[0]:+.2f} to {r[1]:+.2f} per hour'


def warned_share(a, sel):
    c = a[a.crosses & np.asarray(sel, bool)]
    return float((c.lead >= 15).mean()) if len(c) else np.nan


def verdict(ok):
    return 'PASS' if ok else 'FAIL'


def horizon_auroc(I, Y, sc, horizons=HORIZONS):
    """AUROC of the held-out raw score at each horizon, over the known rows of the tested people (reported only)."""
    out = {}
    for h in horizons:
        s = np.full(len(I.tc), np.nan)
        for f in sc:
            s[f['te']] = f['test'][h][f['te']]
        k = ~np.isnan(Y[h]) & ~np.isnan(s)
        out[h] = roc_auc_score(Y[h][k], s[k])
    return out


def cached(path, fn):
    return va.cached(path, fn)
