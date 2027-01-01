"""netsu_stage2a.py: shared code for Netsu_13a and Netsu_13b (our second round of tests).

For 13a it picks GBm's settings inside each fold, using an inner 4-fold split of that fold's training
people. For 13b it adds session weights, the rise inputs, the baseline-free inputs and the grouped
interactions, plus the exploratory run that trains with the version 2 synthetic sessions.

The rules for these tests were fixed on Dec 1, before we ran anything. Every setting, cutoff and weight
is chosen on training people only.
"""
import warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import netsu_core as nc, netsu_bench as nb, netsu_screen as ns
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

S = nc.SEED
FEATS = ns.FEATS                                    # the 17 inputs
CYC_FEATS = ns.CYC_FEATS                            # cyclists: heart rate + air (9), as Step 7
EARLY_STOP_ROWS = 10000                             # HistGradientBoosting turns early stopping on above this many rows ('auto')

# Per-fold settings: settings grid
DEPTHS, RATES, TREES = (3, 5, 7), (0.05, 0.1), (150, 300, 600)
D03 = (5, 0.1, 300)                                 # the working model's setting


def grid():
    """The 18 settings (depth, learning rate, trees). Trees scale with netsu_bench.ITERS (300 in the real run), so a
    smoke test with 20 trees uses 10, 20 and 40 and GBm's own setting stays equal to netsu_bench's GBm."""
    k = nb.ITERS / 300
    return [(d, r, int(round(n * k))) for d in DEPTHS for r in RATES for n in TREES]


def d03():
    return (D03[0], D03[1], int(round(D03[2] * nb.ITERS / 300)))


def gbm_setting(cfg, feats):
    """GBm (class-balanced, seed 42, monotone +1 on netsu_bench.MONO_UP) with depth, learning rate and trees
    from cfg. gbm_setting(d03(), feats) is the same model as netsu_bench.make_model('GBm', feats)."""
    d, r, n = cfg
    return HistGradientBoostingClassifier(max_depth=d, learning_rate=r, max_iter=n, class_weight='balanced', random_state=S,
                                          monotonic_cst={f: 1 for f in feats if f in nb.MONO_UP})


def pick_setting(counts, cfgs):
    """counts[i] = inner false alarms (sessions without an event alerted at the matched 80% cutoff on training people)
    for cfgs[i]. Lowest count wins; ties go to GBm's own setting, then fewer trees, then grid order (shallower, then the
    lower learning rate). Counts are whole sessions, so ties are exact."""
    best = min(counts)
    tied = [c for c, k in zip(cfgs, counts) if k == best]
    if d03() in tied:
        return d03()
    return min(tied, key=lambda c: (c[2], c[0], c[1]))


def _inner_fa(t, s, rows):
    """Sessions without an event alerted (and their number) at the matched 80% cutoff set on these rows' scores."""
    thr = nb.choose_cutoff(t, s, rows)
    a = nb.first_alerts(t, s, thr, rows)
    return int(a[~a.crosses].fired.sum()), int((~a.crosses).sum()), thr


def _grid_scores(X_fit, y_fit, X_score, feats, cfgs):
    """Scores of X_score for every setting in cfgs. One model per (depth, learning rate) with the largest tree count;
    the smaller tree counts are read from its staged predictions, which equal a model fitted with that many trees
    when early stopping is off (fewer than 10,000 rows; checked bit for bit in the notebook). Otherwise each setting
    is fitted on its own."""
    out = {}
    if len(y_fit) <= EARLY_STOP_ROWS:
        for d, r in sorted({(c[0], c[1]) for c in cfgs}):
            ns_ = sorted(c[2] for c in cfgs if c[0] == d and c[1] == r)
            m = gbm_setting((d, r, ns_[-1]), feats).fit(X_fit, y_fit)
            want = set(ns_)
            for i, p in enumerate(m.staged_predict_proba(X_score), start=1):
                if i in want:
                    out[(d, r, i)] = p[:, 1]
    else:
        for c in cfgs:
            out[c] = nc._score(gbm_setting(c, feats).fit(X_fit, y_fit), X_score)
    return out


def evaluate_select(t, feats, masks, cfgs=None, t_test=None, keep=False):
    """netsu_screen.evaluate_masks line for line, with the setting chosen per outer fold: the inner 4-fold person split
    of the training rows gives out-of-fold scores for every setting; pick_setting chooses on those (training people
    only); the chosen setting's inner scores set the alert cutoff (as always) and the chosen setting is fitted on all
    training rows. Returns the evaluate_masks dict plus 'picks' (per fold: chosen setting and every setting's count)."""
    cfgs = grid() if cfgs is None else list(cfgs)
    tt = t if t_test is None else t_test
    pid, y = t.pid.values, t.y.values
    oof = np.full(len(t), np.nan); al = []; on = np.zeros(len(t), bool); folds = []; picks = []
    for tr, te in masks:
        trI = np.flatnonzero(tr); inner = {c: np.full(len(t), np.nan) for c in cfgs}
        for a, b in GroupKFold(4).split(trI, y[trI], pid[trI]):
            sc = _grid_scores(t.iloc[trI[a]][feats], y[trI[a]], t.iloc[trI[b]][feats], feats, cfgs)
            for c in cfgs:
                inner[c][trI[b]] = sc[c]
        res = {c: _inner_fa(t, np.nan_to_num(inner[c], nan=-np.inf), tr) for c in cfgs}
        counts = [res[c][0] for c in cfgs]
        cfg = pick_setting(counts, cfgs)
        thr = res[cfg][2]                                   # = nb.choose_cutoff(t, inner scores of the chosen setting, tr)
        m = gbm_setting(cfg, feats).fit(t.loc[tr, feats], y[tr])
        oof[te] = nc._score(m, tt.loc[te, feats])
        on[te] = oof[te] >= thr
        al.append(nb.first_alerts(t, np.nan_to_num(oof, nan=-np.inf), thr, te))
        picks.append(dict(setting=cfg, counts=dict(zip(cfgs, counts)), no_event=res[cfg][1], thr=thr))
        if keep:
            folds.append(dict(tr=tr, te=te, inner={c: v[tr] for c, v in inner.items()}, thr=thr))
    tested = ~np.isnan(oof)
    a = pd.concat(al, ignore_index=True)
    yt = y[tested]
    r = {'AUROC': roc_auc_score(yt, oof[tested]) if len(np.unique(yt)) > 1 else np.nan, **nb.summarise(a),
         'Time on alert, sessions without event': on[tested & ~t.crosses.values.astype(bool)].mean()}
    am = nb.first_alerts(t, np.nan_to_num(oof, nan=-np.inf), nb.choose_cutoff(t, np.nan_to_num(oof, nan=-np.inf), tested), tested)
    r['False alarms (matched 80%)'] = am[~am.crosses].fired.mean()
    out = dict(metrics=r, oof=oof, alerts=a, matched=am, picks=picks)
    if keep:
        out['folds'] = folds
    return out


def evaluate_select_people(t, feats, folds, **kw):
    return evaluate_select(t, feats, ns.person_masks(t, folds), **kw)


def loco_select(t, feats, folds, cfgs=None):
    """netsu_screen.loco with the setting chosen inside each (condition, fold) on its own training rows."""
    pid, cond = t.pid.values, t.cond.values
    out = {}
    for c in sorted(np.unique(cond)):
        masks = [(np.isin(pid, a) & (cond != c), np.isin(pid, b) & (cond == c)) for a, b in folds]
        masks = [(tr, te) for tr, te in masks if te.any()]
        out[int(c)] = evaluate_select(t, feats, masks, cfgs)
    return out


def _ext_tail(test, s, thr, rows):
    """The last part of netsu_bench.external_test, unchanged."""
    a = nb.first_alerts(test, s, thr, rows)
    am = nb.first_alerts(test, s, nb.choose_cutoff(test, s, rows), rows)
    yt = test.y.values[rows]
    x = a[~a.crosses]
    tt = test[rows].assign(_s=s[rows])
    within = [roc_auc_score(g.y, g._s) for _, g in tt.groupby('trial') if g.y.nunique() > 1]
    r = {'AUROC': roc_auc_score(yt, s[rows]) if len(np.unique(yt)) > 1 else np.nan,
         'AUROC within each person': float(np.mean(within)) if within else np.nan, 'People with both answers': len(within), **nb.summarise(a),
         'False alarms (matched 80%)': am[~am.crosses].fired.mean(),
         'Sessions without event alerted': f'{int(x.fired.sum())} of {len(x)}'}
    return dict(metrics=r, scores=s, alerts=a, matched=am, cutoff=thr)


def external_select(train, test, feats, rows=None, cfgs=None):
    """netsu_bench.external_test with the per-fold choice of settings: the inner 5-fold person split of PROSPIE (the split
    external_test already uses for its cutoff) gives every setting's out-of-fold scores; pick_setting chooses; the
    chosen setting's inner scores set the cutoff; the chosen setting is fitted on every PROSPIE person."""
    cfgs = grid() if cfgs is None else list(cfgs)
    pid, y = train.pid.values, train.y.values
    inner = {c: np.full(len(train), np.nan) for c in cfgs}
    for a, b in GroupKFold(5).split(train, y, pid):
        sc = _grid_scores(train.iloc[a][feats], y[a], train.iloc[b][feats], feats, cfgs)
        for c in cfgs:
            inner[c][b] = sc[c]
    allr = np.ones(len(train), bool)
    res = {c: _inner_fa(train, inner[c], allr) for c in cfgs}
    counts = [res[c][0] for c in cfgs]
    cfg = pick_setting(counts, cfgs)
    thr = res[cfg][2]
    m = gbm_setting(cfg, feats).fit(train[feats], y)
    rows = np.ones(len(test), bool) if rows is None else np.asarray(rows, bool)
    s = np.full(len(test), -np.inf); s[rows] = nc._score(m, test.loc[rows, feats])
    out = _ext_tail(test, s, thr, rows)
    out['picks'] = [dict(setting=cfg, counts=dict(zip(cfgs, counts)), no_event=res[cfg][1], thr=thr)]
    return out


# Session weights: every session and both classes weigh the same
def session_class_weights(t):
    """Every session's training rows sum to the same weight, and the yes rows and the no rows sum to the same total
    (one ratio r found by bisection); mean weight 1. Uses no clothing or condition."""
    tc, y = t.tc.values, t.y.values

    def fn(idx):
        yk = y[idx]; _, sk = np.unique(tc[idx], return_inverse=True)
        p = np.bincount(sk, weights=(yk == 1).astype(float)); n = np.bincount(sk, weights=(yk == 0).astype(float))
        lo, hi = -30.0, 30.0
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if np.sum(np.exp(mid) * p / (np.exp(mid) * p + n)) < len(p) / 2 else (lo, mid)
        r = np.exp((lo + hi) / 2); w = np.where(yk == 1, r, 1.0) / (r * p[sk] + n[sk])
        return w * len(idx) / w.sum()
    return fn


def s202_model(feats):
    """GBm settings and monotone set, no class_weight: the balance is in the weights."""
    return HistGradientBoostingClassifier(max_depth=5, learning_rate=0.1, max_iter=nb.ITERS, random_state=S,
                                          monotonic_cst={f: 1 for f in feats if f in nb.MONO_UP})


# New inputs: rise inputs and baseline-free inputs
RISE = ['hr_rise5', 'hr_rise15', 'wr_rise5', 'wr_rise15']
DMIN = ['hr_dmin', 'wr_dmin']
BASELINE = ['hr_dbase', 'wr_dbase']
F_S203 = FEATS + RISE                                          # 21 inputs: GBm's 17 + 4 rises
F_S204 = [f for f in FEATS if f not in BASELINE] + DMIN + RISE  # 21 inputs: baseline pair out, 6 in (baseline-free inputs)
CYC_S203 = CYC_FEATS + ['hr_rise5', 'hr_rise15']               # cyclists: heart-rate subset of the rise inputs pack
CYC_S204 = CYC_FEATS + ['hr_dmin', 'hr_rise5', 'hr_rise15']    # cyclists: heart-rate subset of the baseline-free inputs pack
MONO_S204 = (set(nb.MONO_UP) - set(BASELINE)) | set(DMIN)      # baseline-free inputs: the two new level inputs are monotone +1


def rise(x, k):
    """Change of x over the last k rows (one row per minute), x[i] - x[i - k]. When fewer than k earlier rows exist
    in the session, the change over the rows that exist is scaled up to k minutes: (x[i] - x[i - j]) * k / j with
    j = the rows available. NaN on the first row, or when either value is missing."""
    x = np.asarray(x, float); i = np.arange(len(x)); j = np.minimum(k, i)
    out = np.full(len(x), np.nan); ok = j > 0
    out[ok] = (x[ok] - x[i[ok] - j[ok]]) * k / j[ok]
    return out


def add_inputs(g):
    """New inputs for ONE session (after netsu_core.build_inputs). Current and past minutes only."""
    g = g.copy()
    for src, p in [('hr_f', 'hr'), ('sk_lowerarm_f', 'wr')]:
        m5 = g[src].rolling(5, min_periods=1).mean().values                 # 5-min mean of the carried-forward reading
        g[f'{p}_rise5'], g[f'{p}_rise15'] = rise(m5, 5), rise(m5, 15)
        g[f'{p}_dmin'] = g[src] - g[src].expanding().min()                  # value minus the running session minimum
    return g


def make_table_plus(df, label='new', window='session'):
    """netsu_bench.make_table with add_inputs applied to every session: same rows, same order, same columns plus the
    new inputs (checked in the notebook)."""
    lab = nb.add_labels(df, label, window)
    f = pd.concat([add_inputs(nc.build_inputs(g)) for _, g in lab.groupby('trial', sort=False)])
    t = f[(f.tmin >= 10) & f.y.notna()].sort_values(['trial', 'tmin']).reset_index(drop=True)
    t['tc'] = pd.factorize(t.trial)[0]
    return t


def s204_model(feats):
    return HistGradientBoostingClassifier(max_depth=5, learning_rate=0.1, max_iter=nb.ITERS, class_weight='balanced', random_state=S,
                                          monotonic_cst={f: 1 for f in feats if f in MONO_S204})


# Grouped interactions: interaction-limited GBm
HR7 = ['hr_f', 'hr_dbase', 'hr_m10', 'hr_m30', 'hr_m60', 'hr_slope10', 'hr_slope30']
WR7 = ['sk_lowerarm_f', 'wr_dbase', 'wr_m10', 'wr_m30', 'wr_m60', 'wr_slope10', 'wr_slope30']
ENV3 = ['env_t_f', 'env_rh_f', 'solar_on']


def s205_model(feats):
    """GBm settings and monotone set; splits below a heart-rate split use heart-rate inputs only, and the same for
    wrist skin and for the environment (interaction_cst, by column position)."""
    feats = list(feats)
    groups = [[feats.index(f) for f in G if f in feats] for G in (HR7, WR7, ENV3)]
    groups = [g for g in groups if g]                                   # the cyclists' 9 inputs have no wrist-skin group
    assert sorted(sum(groups, [])) == list(range(len(feats))), 'every input must sit in exactly one group'
    return HistGradientBoostingClassifier(max_depth=5, learning_rate=0.1, max_iter=nb.ITERS, class_weight='balanced', random_state=S,
                                          monotonic_cst={f: 1 for f in feats if f in nb.MONO_UP}, interaction_cst=groups)


def register_all():
    ns.register('session weights', s202_model)
    ns.register('baseline-free inputs', s204_model)
    ns.register('grouped interactions', s205_model)


# Outside test and leave one condition out, with options
def external_masks(train, test, feats, kind, rows=None, weight_fn=None):
    """netsu_bench.external_test line for line, building models with netsu_screen.make_model (so the extra kinds
    work) and optional sample weights for every fit. Equal to netsu_bench.external_test for GBm and B4 without
    weights (checked in the notebook)."""
    pid, y = train.pid.values, train.y.values
    inner = np.full(len(train), np.nan)
    for a, b in GroupKFold(5).split(train, y, pid):
        m = ns._fit(kind, feats, train.iloc[a][feats], y[a], weight_fn, a); inner[b] = nc._score(m, train.iloc[b][feats])
    thr = nb.choose_cutoff(train, inner, np.ones(len(train), bool))
    m = ns._fit(kind, feats, train[feats], y, weight_fn, np.arange(len(train)))
    rows = np.ones(len(test), bool) if rows is None else np.asarray(rows, bool)
    s = np.full(len(test), -np.inf); s[rows] = nc._score(m, test.loc[rows, feats])
    return _ext_tail(test, s, thr, rows)


def loco_kw(t, feats, kind, folds, **kw):
    """netsu_screen.loco, line for line, passing options (sample weights) to evaluate_masks."""
    pid, cond = t.pid.values, t.cond.values
    out = {}
    for c in sorted(np.unique(cond)):
        masks = [(np.isin(pid, a) & (cond != c), np.isin(pid, b) & (cond == c)) for a, b in folds]
        masks = [(tr, te) for tr, te in masks if te.any()]
        out[int(c)] = ns.evaluate_masks(t, feats, kind, masks, **kw)
    return out


def loco_pooled(L):
    """Pooled over the held-out conditions: warned 15+ min (event sessions) and false alarms (deployable cutoff)."""
    a = pd.concat([r['alerts'] for r in L.values()], ignore_index=True)
    return ns.warned_share(a), ns.fa_share(a), int(a.crosses.sum()), int((~a.crosses).sum())


# Bootstraps
def rider_boot_auroc(test, rows, s_new, s_ref, level=0.99, n=2000):
    """Paired bootstrap over riders (2,000 resamples, seed 42): resample riders with replacement, recompute the pooled
    AUROC of both scores on the same resampled minutes, keep the change (new minus reference). Resamples with only
    one answer are skipped and counted. Returns (low, high, resamples used)."""
    rows = np.asarray(rows, bool)
    y, p = test.y.values[rows], test.pid.values[rows]
    a, b = np.asarray(s_new)[rows], np.asarray(s_ref)[rows]
    riders = np.unique(p); idx = {q: np.flatnonzero(p == q) for q in riders}
    rng = np.random.default_rng(S); out = []
    for _ in range(n):
        k = np.concatenate([idx[q] for q in rng.choice(riders, len(riders))])
        if len(np.unique(y[k])) > 1:
            out.append(roc_auc_score(y[k], a[k]) - roc_auc_score(y[k], b[k]))
    q = (1 - level) / 2 * 100
    lo, hi = np.percentile(out, [q, 100 - q])
    return float(lo), float(hi), len(out)


def matched_count(r):
    """Sessions without an event alerted at the matched 80% cutoff, and the number of such sessions."""
    m = r['matched']
    return int(m[~m.crosses].fired.sum()), int((~m.crosses).sum())


def realised_share(r):
    """Share of event sessions warned 15+ min at the matched cutoff (at least 80%, not always exactly 80%)."""
    m = r['matched']
    return float((m[m.crosses].lead >= 15).mean())


def setting_name(c):
    return f'depth {c[0]}, learning rate {c[1]}, {c[2]} trees'


# Exploratory arm: GBm trained with the version 2 synthetic sessions
V2_NAME = 'netsu_synthetic_prospie_8h.csv'
V2_MD5 = '10782db73c9ee716792e02a7a714a79b'        # the copy we checked on 2026-12-01


def find_file(candidates, name, roots=(), depth=4):
    """First existing path among `candidates`, then a search by name under each root, up to `depth` folders down."""
    import glob, os
    for p in candidates:
        if p and os.path.exists(p):
            return p
    for r in roots:
        for d in range(depth + 1):
            hits = sorted(glob.glob(os.path.join(r, *(['*'] * d), name)))
            if hits:
                return hits[0]
    return None


def md5(fn):
    import hashlib
    h = hashlib.md5()
    with open(fn, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


class ExtraLedger:
    """Counts v2 rows used and fits that crossed 10,000 training rows (where HistGradientBoosting's automatic early
    stopping turns on, as it does for GBm on the cyclists' full training set)."""
    def __init__(self):
        self.rows, self.fits, self.big = 0, 0, 0


LEDGER = ExtraLedger()


def _fit_extra(kind, feats, t, idx, X, people, forbid):
    """Fit on table rows idx of t plus the v2 bench rows whose origin person is in `people` (never in `forbid`)."""
    Xa, ya = t.iloc[idx][feats], t.y.values[idx]
    if X is not None:
        k = np.isin(X.origin_pid.values, people)
        assert not np.isin(X.origin_pid.values[k], forbid).any(), 'a v2 row of a held-out person reached training'
        assert not np.isin(people, forbid).any()
        Xa = pd.concat([Xa, X.loc[k, feats]], ignore_index=True); ya = np.concatenate([ya, X.y.values[k]])
        LEDGER.rows += int(k.sum())
    LEDGER.fits += 1; LEDGER.big += int(len(ya) > EARLY_STOP_ROWS)
    return ns.make_model(kind, feats).fit(Xa, ya)


def evaluate_extra(t, feats, kind, folds, X=None, keep=False):
    """netsu_screen.evaluate_masks line for line (person folds), with the v2 rows X added to every fit as described in
    _fit_extra. t must hold measured PROSPIE rows only: the inner split, every cutoff and every test row come from t."""
    assert 'is_synthetic' not in t.columns or (t.is_synthetic == 0).all(), 'the test table must hold measured rows only'
    if X is not None:
        assert (X.is_synthetic == 1).all() and not set(X.trial) & set(t.trial)
    pid, y = t.pid.values, t.y.values
    oof = np.full(len(t), np.nan); al = []; on = np.zeros(len(t), bool); folds_out = []
    for tr_p, te_p in folds:
        tr, te = np.isin(pid, tr_p), np.isin(pid, te_p)
        trI = np.flatnonzero(tr); inner = np.full(len(t), np.nan)
        for a, b in GroupKFold(4).split(trI, y[trI], pid[trI]):
            pa, pb = np.unique(pid[trI[a]]), np.unique(pid[trI[b]])
            m = _fit_extra(kind, feats, t, trI[a], X, pa, np.r_[pb, te_p])
            inner[trI[b]] = nc._score(m, t.iloc[trI[b]][feats])
        thr = nb.choose_cutoff(t, np.nan_to_num(inner, nan=-np.inf), tr)
        m = _fit_extra(kind, feats, t, trI, X, np.unique(pid[trI]), te_p)
        oof[te] = nc._score(m, t.loc[te, feats])
        on[te] = oof[te] >= thr
        al.append(nb.first_alerts(t, np.nan_to_num(oof, nan=-np.inf), thr, te))
        if keep:
            folds_out.append(dict(tr=tr, te=te, inner=inner, thr=thr))
    tested = ~np.isnan(oof)
    a = pd.concat(al, ignore_index=True)
    yt = y[tested]
    r = {'AUROC': roc_auc_score(yt, oof[tested]) if len(np.unique(yt)) > 1 else np.nan, **nb.summarise(a),
         'Time on alert, sessions without event': on[tested & ~t.crosses.values.astype(bool)].mean()}
    am = nb.first_alerts(t, np.nan_to_num(oof, nan=-np.inf), nb.choose_cutoff(t, np.nan_to_num(oof, nan=-np.inf), tested), tested)
    r['False alarms (matched 80%)'] = am[~am.crosses].fired.mean()
    out = dict(metrics=r, oof=oof, alerts=a, matched=am)
    if keep:
        out['folds'] = folds_out
    return out
