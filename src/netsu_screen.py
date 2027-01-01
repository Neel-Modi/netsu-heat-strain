"""netsu_screen.py: shared code for Netsu_09 (model recheck) and Netsu_10 (weak spots).

The main function is evaluate_masks(), which does what netsu_bench.evaluate does but for any training
and test rows. We need that to leave out a condition, score corrupted test minutes or use row weights.
The file also registers the extra model types (CatBoost, XGBoost, LightGBM, EBM, TabICLv2), and it has
the person bootstrap, the heart-rate thinning, dropout and spike functions, leave one condition out and
the worst-group cutoff.

Clothing and condition are never inputs. We only use conditions to group sessions.
"""
import os, pickle, hashlib, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import netsu_core as nc, netsu_bench as nb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

S = nc.SEED
FEATS = nb.INPUT_SETS['No schedule (17)']
CYC_FEATS = nb.INPUT_SETS['Heart rate + air (9)']
SUIT_CONDS = (6, 8)                    # impermeable suit (PROSPIE clothing code 2): for grouping results only
GROUP_B_CONDS = (6, 7, 8, 9, 10, 11)
SMOKE_CAP = int(os.environ.get('NETSU_SMOKE_CAP', 0))   # quick test only: cap trees / rounds (0 = the real run)

# Model kinds
_FACTORIES = {}
_BASE_MAKE = getattr(nb, '_screen_base_make', nb.make_model)    # netsu_bench's own make_model (kept if re-imported)
nb._screen_base_make = _BASE_MAKE


def register(kind, factory):
    """factory(feats) -> a new unfitted model with fit(X, y[, sample_weight]) and predict_proba."""
    _FACTORIES[kind] = factory


def make_model(kind, feats=None):
    if kind in _FACTORIES:
        return _FACTORIES[kind](list(feats))
    return _BASE_MAKE(kind, feats)                               # GBm, GB, B4: netsu_bench, unchanged


def install():
    """Let netsu_bench.evaluate / external_test build the kinds added with register(). GBm, GB and B4 are untouched."""
    nb.make_model = make_model


def mono(feats, up=None):
    """+1 for inputs where risk may only rise (GBm's set by default), 0 = free."""
    up = nb.MONO_UP if up is None else set(up)
    return [1 if f in up else 0 for f in feats]


def cap(n):
    return min(n, SMOKE_CAP) if SMOKE_CAP else n


def gbm_variant(up):
    """GBm settings with a different monotone set (suit test arms A and B)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    up = set(up)
    return lambda feats: HistGradientBoostingClassifier(max_depth=5, learning_rate=0.1, max_iter=nb.ITERS, class_weight='balanced',
                                                        random_state=S, monotonic_cst={f: 1 for f in feats if f in up})


def catboost_m(cfg):
    def f(feats):
        from catboost import CatBoostClassifier
        p = dict(iterations=cap(cfg['n']), learning_rate=cfg['lr'], depth=cfg['d'], l2_leaf_reg=cfg['l2']) if cfg else \
            (dict(iterations=cap(1000)) if SMOKE_CAP else {})
        return CatBoostClassifier(**p, auto_class_weights='Balanced', monotone_constraints=mono(feats), random_seed=S,
                                  thread_count=-1, verbose=0, allow_writing_files=False)
    return f


class PosWeighted:
    """XGBoost with scale_pos_weight = negatives / positives of the rows it is trained on (Netsu_04's balance rule)."""
    def __init__(self, build):
        self.build = build

    def fit(self, X, y, sample_weight=None):
        y = np.asarray(y)
        self.model_ = self.build(float((y == 0).sum() / max((y == 1).sum(), 1))).fit(X, y, sample_weight=sample_weight)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def xgboost_m(cfg):
    def f(feats):
        from xgboost import XGBClassifier
        p = dict(n_estimators=cap(cfg['n']), learning_rate=cfg['lr'], max_depth=cfg['d'], subsample=cfg['ss'],
                 colsample_bytree=cfg['cs'], min_child_weight=cfg['mcw'], reg_lambda=cfg['l2']) if cfg else \
            (dict(n_estimators=cap(100)) if SMOKE_CAP else {})
        return PosWeighted(lambda spw: XGBClassifier(**p, scale_pos_weight=spw, monotone_constraints=tuple(mono(feats)),
                                                     eval_metric='logloss', n_jobs=-1, random_state=S))
    return f


def lightgbm_m(cfg):
    def f(feats):
        from lightgbm import LGBMClassifier
        p = dict(n_estimators=cap(cfg['n']), learning_rate=cfg['lr'], num_leaves=cfg['nl'], subsample=cfg['ss'], subsample_freq=1,
                 colsample_bytree=cfg['cs'], min_child_samples=cfg['mcs'], reg_lambda=cfg['l2']) if cfg else \
            (dict(n_estimators=cap(100)) if SMOKE_CAP else {})
        return LGBMClassifier(**p, class_weight='balanced', monotone_constraints=mono(feats), n_jobs=-1, random_state=S, verbose=-1)
    return f


def ebm(cfg):
    def f(feats):
        from interpret.glassbox import ExplainableBoostingClassifier
        p = dict(interactions=cfg['i'], learning_rate=cfg['lr'], max_bins=cfg['b'], outer_bags=4) if cfg else {}
        if SMOKE_CAP:
            p.update(outer_bags=1, max_rounds=SMOKE_CAP)
        return ExplainableBoostingClassifier(**p, n_jobs=-1, random_state=S)
    return f


class ContextCap:
    """Smoke test only: TabICL on a CPU with a random subset of the training rows. Never used in the real run."""
    def __init__(self, model, n):
        self.model, self.n = model, n

    def fit(self, X, y):
        k = np.sort(np.random.default_rng(S).permutation(len(y))[:self.n]) if len(y) > self.n else np.arange(len(y))
        self.model.fit(X.iloc[k], np.asarray(y)[k]); self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)


def tabicl_v2(device='cuda', smoke_context=None):
    def f(feats):
        from tabicl import TabICLClassifier
        if smoke_context:
            return ContextCap(TabICLClassifier(n_estimators=1, device=device, random_state=S), smoke_context)
        return TabICLClassifier(device=device, random_state=S)  # library defaults: v2 checkpoint, 8 ensemble members
    return f


# Netsu_04 settings (most picked)
# The 20 random settings Netsu_04 tried per model, rebuilt with Netsu_04's own seeded code (netsu_bakeoff.configs,
# copied exactly). Used to cross-check the saved Netsu_04 file and to list what the pick was chosen from.
_lu = lambda r, a, b: float(np.exp(r.uniform(np.log(a), np.log(b))))
_ch = lambda r, xs: xs[r.integers(len(xs))]
NETSU04_SPACES = {
    'CatBoost': lambda r: dict(n=int(r.integers(100, 600)), lr=_lu(r, 0.01, 0.3), d=int(r.integers(2, 9)), l2=_lu(r, 1, 10)),
    'XGBoost': lambda r: dict(n=int(r.integers(100, 600)), lr=_lu(r, 0.01, 0.3), d=int(r.integers(2, 9)), ss=float(r.uniform(0.5, 1)),
                              cs=float(r.uniform(0.5, 1)), mcw=_lu(r, 1, 20), l2=_lu(r, 1e-3, 10)),
    'LightGBM': lambda r: dict(n=int(r.integers(100, 600)), lr=_lu(r, 0.01, 0.3), nl=int(r.integers(4, 64)), ss=float(r.uniform(0.5, 1)),
                               cs=float(r.uniform(0.5, 1)), mcs=int(r.integers(10, 200)), l2=_lu(r, 1e-3, 10)),
    'Explainable boosting (EBM)': lambda r: dict(i=int(r.integers(0, 11)), lr=_lu(r, 0.005, 0.1), b=_ch(r, [64, 128, 256])),
}


def netsu04_candidates(name, n=20):
    r = np.random.default_rng(S + sum(map(ord, name)))
    return [NETSU04_SPACES[name](r) for _ in range(n)]


def netsu04_settings(path, candidates):
    """Netsu_04 saved, per model, the setting each of its 5 outer folds picked on training people (A_<model>.pkl in
    My Drive/Netsu_bakeoff_results). We fixed this rule before any Netsu_09 run: take the setting picked in the most folds; if
    several tie, the one with the lowest mean inner score over the 5 folds (Netsu_04's own 'overall best' measure:
    false alarms at the 80% bar minus 0.01 x AUROC). Returns (setting or None, note)."""
    if not os.path.exists(path):
        return None, 'Netsu_04 file not found: library defaults'
    r = pickle.load(open(path, 'rb'))
    C = r['configs']
    same = len(C) == len(candidates) and all(set(a) - {'spw'} == set(b) and all(np.isclose(a[k], b[k], rtol=1e-12) for k in b)
                                             for a, b in zip(C, candidates))
    picks = [next(i for i, c in enumerate(C) if c == f['cfg']) for f in r['folds']]
    counts = pd.Series(picks).value_counts()
    top = counts[counts == counts.max()].index.tolist()
    mean_obj = np.asarray(r['obj']).mean(0)
    best = min(top, key=lambda i: (mean_obj[i], i))
    cfg = {k: v for k, v in C[best].items() if k != 'spw'}
    sha = hashlib.sha256(open(path, 'rb').read()).hexdigest()[:12]
    note = (f"Netsu_04 setting #{best}, picked in {int(counts[best])} of 5 folds (picks: {picks}); "
            f"file sha256 {sha}; candidate list {'matches' if same else 'DIFFERS from'} the Netsu_04 code")
    return cfg, note


# The bench, with row masks
def person_masks(t, folds):
    pid = t.pid.values
    return [(np.isin(pid, a), np.isin(pid, b)) for a, b in folds]


def _fit(kind, feats, X, y, weight_fn, idx):
    m = make_model(kind, feats)
    return m.fit(X, y) if weight_fn is None else m.fit(X, y, sample_weight=weight_fn(idx))


def evaluate_masks(t, feats, kind, masks, t_test=None, weight_fn=None, keep=False):
    """netsu_bench.evaluate, line for line, with (training rows, test rows) masks instead of people.
    t_test: table with the same rows (same order) whose inputs are used to score the test rows (corrupted-sensor tests);
    training and the inner split always use t. weight_fn(row positions) -> sample weights for training.
    keep: also return per fold the inner scores of the training rows and the alert cutoff (for the worst-group cutoff test)."""
    tt = t if t_test is None else t_test
    if t_test is not None:
        assert len(tt) == len(t) and (tt.trial.values == t.trial.values).all() and (tt.tmin.values == t.tmin.values).all()
    pid, y = t.pid.values, t.y.values
    oof = np.full(len(t), np.nan); al = []; on = np.zeros(len(t), bool); folds = []
    for tr, te in masks:
        trI = np.flatnonzero(tr); inner = np.full(len(t), np.nan)
        for a, b in GroupKFold(4).split(trI, y[trI], pid[trI]):
            m = _fit(kind, feats, t.iloc[trI[a]][feats], y[trI[a]], weight_fn, trI[a])
            inner[trI[b]] = nc._score(m, t.iloc[trI[b]][feats])
        thr = nb.choose_cutoff(t, np.nan_to_num(inner, nan=-np.inf), tr)
        m = _fit(kind, feats, t.loc[tr, feats], y[tr], weight_fn, trI)
        oof[te] = nc._score(m, tt.loc[te, feats])
        on[te] = oof[te] >= thr
        al.append(nb.first_alerts(t, np.nan_to_num(oof, nan=-np.inf), thr, te))
        if keep:
            folds.append(dict(tr=tr, te=te, inner=inner, thr=thr))
    tested = ~np.isnan(oof)
    a = pd.concat(al, ignore_index=True)
    yt = y[tested]
    r = {'AUROC': roc_auc_score(yt, oof[tested]) if len(np.unique(yt)) > 1 else np.nan, **nb.summarise(a),
         'Time on alert, sessions without event': on[tested & ~t.crosses.values.astype(bool)].mean()}
    am = nb.first_alerts(t, np.nan_to_num(oof, nan=-np.inf), nb.choose_cutoff(t, np.nan_to_num(oof, nan=-np.inf), tested), tested)
    r['False alarms (matched 80%)'] = am[~am.crosses].fired.mean()
    out = dict(metrics=r, oof=oof, alerts=a, matched=am)
    if keep:
        out['folds'] = folds
    return out


def evaluate(t, feats, kind, folds, **kw):
    """Person split (folds = list of (training people, test people)), as netsu_bench.evaluate."""
    return evaluate_masks(t, feats, kind, person_masks(t, folds), **kw)


def session_weights(t):
    """Suit test arm C: each session's training rows sum to the same weight (mean weight 1). Uses no clothing or condition."""
    tc = t.tc.values

    def fn(idx):
        c = np.bincount(tc[idx]); w = 1.0 / c[tc[idx]]
        return w * len(idx) / w.sum()
    return fn


def cached(path, fn):
    return nb.cached(path, fn)


def key_path(folder, key):
    return f"{folder}/" + "".join(ch if ch.isalnum() else "_" for ch in key).strip("_") + ".pkl" if folder else None


# Bootstraps (same resampling as netsu_bench.boot_vs)
def boot_range(a, base, level=0.95, what='fa', sel=None, n=2000):
    """Paired person bootstrap on the same sessions: 2,000 resamples of people with the seed and loop of
    netsu_bench.boot_vs. what='fa': change (a minus base) in the share of sessions without an event that got an alert.
    what='warned': change in the share of event sessions warned 15+ min ahead (the second helper our test plan
    needed). sel: optional mask over base's rows (for example suit sessions). Returns (low, high) of the
    central `level` range, as fractions. At level 0.95 with what='fa' the text equals netsu_bench.boot_vs."""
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


def fmt_range(r):
    return f'{r[0] * 100:+.0f} to {r[1] * 100:+.0f} pts'


# Per-session helpers
def session_info(df):
    s = df.groupby('trial').agg(cond=('cond', 'first'), clothing=('clothing', 'first'), sex=('sex', 'first'))
    s['suit'] = s.clothing.eq(2)
    return s


def add_info(a, info):
    return a.assign(cond=a.trial.map(info.cond).values, suit=a.trial.map(info.suit).values.astype(bool))


def warned_share(a, sel=None):
    c = a[a.crosses] if sel is None else a[a.crosses & np.asarray(sel, bool)]
    return float((c.lead >= 15).mean()) if len(c) else np.nan


def fa_share(a, sel=None):
    x = a[~a.crosses] if sel is None else a[~a.crosses & np.asarray(sel, bool)]
    return float(x.fired.mean()) if len(x) else np.nan


# Heart-rate changes (made before the inputs are built)
def thin_hr(df, conds=GROUP_B_CONDS, step=5):
    """Keep one heart-rate reading every `step` minutes (at minutes 0, 5, 10, ..., as group A was recorded) in the
    sessions of `conds`; the 5-min forward fill and the averages then work as they do for group A."""
    d = df.copy()
    m = d.cond.isin(conds).values & (np.round(d.tmin.values).astype(int) % step != 0)
    d.loc[m, 'hr'] = np.nan
    return d


def hr_dropout(df, share, seed=S, gap=(1, 10)):
    """Sensor dropout: in every session, gaps of 1 to 10 minutes (length drawn at random) are placed at random until
    `share` of the session's heart-rate readings are gone (rounded to whole readings; the last gap is cut short)."""
    d = df.copy(); hr = d.hr.values.astype(float).copy(); rng = np.random.default_rng(seed)
    for _, ix in sorted(d.groupby('trial').indices.items()):
        ix = np.asarray(ix); have = int(np.isfinite(hr[ix]).sum()); target = int(round(share * have)); gone = 0
        while gone < target:
            L = int(rng.integers(gap[0], gap[1] + 1)); s0 = int(rng.integers(0, len(ix)))
            span = ix[s0:s0 + L]; span = span[np.isfinite(hr[span])][:target - gone]
            hr[span] = np.nan; gone += len(span)
    d['hr'] = hr
    return d


def hr_spikes(df, per_hour=2.0, seed=S, size=(30, 60), length=(1, 2)):
    """Short glitches: in every session, about `per_hour` spikes per hour; each spike raises 1 to 2 consecutive
    heart-rate readings by 30 to 60 bpm (drawn at random)."""
    d = df.copy(); hr = d.hr.values.astype(float).copy(); rng = np.random.default_rng(seed)
    for _, ix in sorted(d.groupby('trial').indices.items()):
        ix = np.asarray(ix); have = ix[np.isfinite(hr[ix])]
        n_sp = int(round(len(ix) / 60 * per_hour))
        for _ in range(n_sp if len(have) else 0):
            s0 = int(rng.integers(0, len(have))); L = int(rng.integers(length[0], length[1] + 1))
            hr[have[s0:s0 + L]] += float(rng.uniform(*size))
    d['hr'] = hr
    return d


def same_rows(a, b):
    return len(a) == len(b) and (a.trial.values == b.trial.values).all() and (a.tmin.values == b.tmin.values).all() and \
        np.array_equal(a.y.values, b.y.values)


# Sampling test (a): leave one condition out
def loco(t, feats, kind, folds):
    """For each condition and each person fold: train on the fold's training people without that condition, test on
    the fold's test people in that condition. Cutoff set on training people (inner split), as always."""
    pid, cond = t.pid.values, t.cond.values
    out = {}
    for c in sorted(np.unique(cond)):
        masks = [(np.isin(pid, a) & (cond != c), np.isin(pid, b) & (cond == c)) for a, b in folds]
        masks = [(tr, te) for tr, te in masks if te.any()]
        out[int(c)] = evaluate_masks(t, feats, kind, masks)
    return out


# Worst-group cutoff rule
def cutoff_worst(t, s, rows, share=0.80, lead=15, floor=0.65, min_events=8):
    """Rule W: the highest cutoff (same candidate grid as netsu_bench.choose_cutoff) that warns `share` of the event
    sessions in `rows` at least `lead` min ahead AND warns `floor` of the event sessions of every condition that has at
    least `min_events` event sessions in `rows`. Set on training people only."""
    st = nb._starts(t); tc = t.tc.values
    v = np.where(rows & (t.mins_to_cross.values >= lead), s, -np.inf)
    M = np.maximum.reduceat(v, st)
    sess = np.zeros(len(st), bool); sess[np.unique(tc[rows])] = True
    ev = sess & t.crosses.values[st].astype(bool)
    cond = t.cond.values[st]
    thr = np.quantile(s[rows], np.linspace(0.995, 0.05, 120))
    ok = (M[ev][:, None] >= thr[None, :]).mean(0) >= share
    for c in np.unique(cond[ev]):
        g = ev & (cond == c)
        if g.sum() >= min_events:
            ok &= (M[g][:, None] >= thr[None, :]).mean(0) >= floor
    return thr[np.argmax(ok)] if ok.any() else np.quantile(s[rows], 0.05)


def alerts_with(t, res, cut_fn):
    """Alerts on the test people of every fold of a kept evaluation, with the cutoff from cut_fn(inner scores, training rows)."""
    out = []
    for f in res['folds']:
        thr = cut_fn(np.nan_to_num(f['inner'], nan=-np.inf), f['tr'])
        out.append(nb.first_alerts(t, np.nan_to_num(res['oof'], nan=-np.inf), thr, f['te']))
    return pd.concat(out, ignore_index=True)


# Rule printing
def verdict(ok):
    return 'PASS' if ok else 'FAIL'
