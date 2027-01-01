"""netsu_stage2c.py: shared code for Netsu_19, where GBm is trained with our synthetic data.

Part A trains GBm on measured PROSPIE only (A0), then adds the version 2 sessions (A1), the version 3
continuation rows (A2), or both (A3). It is always tested on measured rows of held-out people.
Part B scores the same models on the held-out people's simulated minutes, kept apart from measured rows.

One thing to know about early stopping. scikit-learn turns it on by itself once a fit has more than
10,000 rows, and then the model is fitted on 90% of its rows. A0 stays under 10,000 rows but A1 to A3
do not, so make_gbm() switches early stopping off everywhere. Otherwise the versions would differ in
more than their data.

We split by the original person, so a synthetic session always follows the person it was built from.
"""
import gzip, os, pickle, warnings
from types import SimpleNamespace
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import netsu_core as nc, netsu_bench as nb, netsu_alerts_v2 as va, netsu_tte as tt, netsu_explore as nx
import synth_loader as asl
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

S = nc.SEED
FEATS = va.FEATS                                   # the 17 inputs
HOLD = 10                                          # minutes between alerts (the 10-minute hold)

# the synthetic files, as we checked them on 2026-12-01
V3_NAME, V2_NAME = 'netsu_prospie_real_plus_extended_8h.csv', 'netsu_synthetic_prospie_8h.csv'
V3_MD5, V2_MD5 = 'c8505dde4c6f9eb2d35138aff2d20dc1', '10782db73c9ee716792e02a7a714a79b'

# Settings fixed before the run (Part A, synthetic training)
ARMS = {'A0': (), 'A1': ('v2',), 'A2': ('v3',), 'A3': ('v2', 'v3')}
ARM_NAME = {'A0': 'A0 measured PROSPIE only', 'A1': 'A1 + v2 sessions', 'A2': 'A2 + v3 continuation rows',
            'A3': 'A3 + v2 and v3 (planned arm)'}
LEVEL, N_BOOT = 0.99, 2000                         # paired person bootstrap, seed 42 (netsu_core.SEED), main split
SUIT_GUARD = 0.08                                  # suit warned 15+ min at most 8 pts below A0
N01_PER_SPLIT = [20, 24, 22, 23, 22, 21, 20, 25, 22, 19, 16]   # GBm at matched 80%, main + reshuffles 1 to 10 (Step 7)
COMPARISON_NO, COMPARISON_CAP = 17, 17             # synthetic training is comparison 17 of at most 17 (one planned comparison was dropped)

# Part B captions
PARTB_TITLE = "On our simulated 8-hour data (not measured):"
PARTB_CAVEATS = (
    "Simulated labels: every answer in these tables comes from our simulated core temperature, not from a measurement.",
    "Heart rate in the v3 continuations is bounded at 205 bpm (over all 155 continuations, 8,853 simulated minutes above "
    "200 bpm, 5,844 at exactly 205; the highest measured PROSPIE heart rate is 198.1; the count inside this test set is in "
    "step 3). Alerts driven by heart rate in those stretches are not behaviour.",
    "The generator continues the 39 sessions PROSPIE stopped (heat intolerance or 39.5 C) with invented work. Those "
    "sessions are not in these tables: their event happened in the measured part, so they have no simulated test minute.",
    "The simulated minutes have not been checked against real multi-hour recordings. Engineering simulation; not evidence.",
)


# Data
def find_data(places, name, roots=(), depth=4):
    return nx.find_file(places, name=name, roots=roots, depth=depth)


class ExtraRows:
    """Extra training rows (bench layout), each tied to its original person (ppid_T = origin_pid), synthetic only.
    The attributes T and ppid_T are what netsu_explore.fit_bench reads, so the same rule code applies."""
    def __init__(self, name, T):
        T = T.reset_index(drop=True)
        assert (T.is_synthetic == 1).all(), f'{name}: extra training rows must all be synthetic'
        assert T.y.notna().all()
        self.name, self.T = name, T
        self.ppid_T = T.origin_pid.values.astype(int)

    def facts(self):
        s = self.T.groupby('trial').crosses.first().astype(bool)
        return {'Rows (bench minutes with a known answer)': len(self.T), 'Sessions': int(s.size),
                'Sessions with a simulated event / without': f'{int(s.sum())} / {int((~s).sum())}',
                'Original people': len(np.unique(self.ppid_T)), 'Rows with answer yes': int(self.T.y.sum())}


def _retc(t):
    t = t.reset_index(drop=True)
    t['tc'] = pd.factorize(t.trial)[0]
    return t


def build_all(df, v3, v2):
    """Every table of the notebook from the three minute files (netsu_core.load_prospie, synth_loader.load_v3 and
    load_v2). Returns a namespace:
      T, W, I   the measured bench table and band minutes (netsu_bench, netsu_alerts_v2), unchanged code
      E         {'v2', 'v3'}: extra training rows. v2: every labelled minute of the 12 v2 sessions; v3: the labelled
                synthetic minutes of the full 8-hour sessions (netsu_bench label on the whole session, the event label)
      B3, B2    Part B bench tables: v3 continuation minutes (synthetic rows only) and v2 sessions; pid = original person
      I3, I2    Part B band minutes: the same sessions, synthetic minutes only, from minute 10 (v2) or from the first
                simulated minute (v3) to the event or minute 480"""
    T = nb.make_table(df, 'new', 'session')
    W = va.build_window(df); I = va.Index(W)
    va.check_against_bench(I, T)
    F3 = nb.make_table(v3, 'new', 'session')
    S3 = F3[F3.is_synthetic == 1]
    F2 = nb.make_table(v2, 'new', 'session')
    E = {'v2': ExtraRows('v2', F2), 'v3': ExtraRows('v3', S3)}
    B3 = _retc(S3.copy())
    B2 = _retc(F2.assign(synth_id=F2.pid, pid=F2.origin_pid))
    W3 = va.build_window(v3[v3.trial.isin(B3.trial.unique())])
    W3 = _retc(W3[W3.is_synthetic == 1].copy())
    W2 = va.build_window(v2.assign(pid=v2.origin_pid))
    I3, I2 = va.Index(W3), va.Index(W2)
    for B, Ix in ((B3, I3), (B2, I2)):                  # the band minutes hold the Part B bench rows unchanged
        Bw = Ix.W[Ix.bench]
        assert len(Bw) == len(B) and (Bw.trial.values == B.trial.values).all() and np.array_equal(Bw.y.values, B.y.values)
        assert (B.is_synthetic == 1).all() and (Ix.W.is_synthetic == 1).all(), 'Part B tables must hold synthetic rows only'
    return SimpleNamespace(T=T, W=W, I=I, E=E, B3=B3, B2=B2, I3=I3, I2=I2, F3=F3)


def check_measured_v3(T, v3, feats=FEATS):
    """v3's measured rows through the bench give the bench table made from the MD5-checked PROSPIE file."""
    R = nb.make_table(asl.real_only(v3), 'new', 'session')
    ok = (len(R) == len(T) and (R.trial.values == T.trial.values).all() and np.array_equal(R.tmin.values, T.tmin.values)
          and np.array_equal(R.y.values, T.y.values) and np.array_equal(R.crosses.values, T.crosses.values))
    dif = float(np.nanmax(np.abs(R[feats].values - T[feats].values)))
    return ok and dif < 1e-9, dif


def check_test_rows(T, v3, folds):
    """For every fold: the test rows are measured rows of the test people (synth_loader.test_rows and
    assert_real_test), covering exactly the test people's sessions. Raises on any synthetic row."""
    key = lambda t: set(t.trial.astype(str) + '@' + t.tmin.round(6).astype(str))
    for tr_p, te_p in folds:
        ref = asl.test_rows(v3, te_p)                      # measured rows only; raises if asked for synthetic rows
        te = asl.assert_real_test(T[T.pid.isin(te_p)].assign(is_synthetic=0))
        assert key(te) <= key(ref) and set(te.trial) == set(ref.trial), 'test rows are not the test people\'s measured rows'
        assert not set(te.pid) & set(tr_p)
    return True


# Model and fits
def make_gbm(feats):
    """netsu_bench.make_model('GBm') with early stopping off (300 trees on every training row; see the module note)."""
    m = nb.make_model('GBm', feats)
    m.set_params(early_stopping=False)
    return m


class Ledger:
    """Counts extra rows used in fits (rule: never an extra row of a held-out person)."""
    def __init__(self):
        self.rows, self.fits = 0, 0

    def add(self, n):
        self.rows += int(n); self.fits += 1


LEDGER = Ledger()


def fit_arm(feats, t, idx, extras=(), people=None, forbid=()):
    """netsu_explore.fit_bench, line for line, with make_gbm: fit on rows idx of t plus the extra rows whose original
    person is in `people`; asserts that no extra row of a person in `forbid` is used."""
    X, y = t.iloc[idx][feats], t.y.values[idx]
    if extras:
        assert not np.isin(people, forbid).any()
        parts, ys = [], []
        for E in extras:
            k = np.isin(E.ppid_T, people)
            assert not np.isin(E.ppid_T[k], forbid).any(), 'an extra row of a held-out person reached training'
            parts.append(E.T.loc[k, feats]); ys.append(E.T.y.values[k]); LEDGER.add(k.sum())
        X = pd.concat([X] + parts, ignore_index=True); y = np.concatenate([y] + ys)
    return make_gbm(feats).fit(X, y)


def fold_fits(I, folds, extras=(), tables=None, feats=FEATS):
    """Per outer fold, netsu_alerts_v2.split_scores line for line (training bench rows in bench order, inner 4-fold split
    by person, inner scores for every band minute of the inner held-out people), with fit_arm adding extra rows of
    the people each fit may see. The fold's final model also scores every row of the test people in `tables`
    (name -> table with pid = original person). Returns a list of dicts (tr, te, inner, test, other, tr_p, te_p, n_train)."""
    W, pid, y = I.W, I.pid_row, I.y
    bidx = np.flatnonzero(I.bench)
    res = []
    for tr_p, te_p in folds:
        tr, te = np.isin(pid, tr_p), np.isin(pid, te_p)
        trI = bidx[tr[bidx]]
        inner = np.full(len(W), np.nan)
        for a, b in GroupKFold(4).split(trI, y[trI], pid[trI]):
            pa, pb = np.unique(pid[trI[a]]), np.unique(pid[trI[b]])
            m = fit_arm(feats, W, trI[a], extras, pa, np.r_[pb, te_p])
            ho = np.isin(pid, pb)
            inner[ho] = nc._score(m, W.loc[ho, feats])
        people = np.unique(pid[trI])
        m = fit_arm(feats, W, trI, extras, people, te_p)
        used = np.concatenate([E.ppid_T[np.isin(E.ppid_T, people)] for E in extras]) if extras else np.array([], int)
        asl.assert_person_split(pd.DataFrame({'origin_pid': np.r_[people, used]}), pd.DataFrame({'origin_pid': np.asarray(te_p)}))
        test = np.full(len(W), np.nan); test[te] = nc._score(m, W.loc[te, feats])
        other = {}
        for k, t in (tables or {}).items():
            r = np.isin(t.pid.values, te_p); x = np.full(len(t), np.nan)
            if r.any():
                x[r] = nc._score(m, t.loc[r, feats])
            other[k] = x
        res.append(dict(tr=tr, te=te, inner=inner, test=test, other=other, tr_p=np.asarray(tr_p), te_p=np.asarray(te_p),
                        n_train=int(len(trI) + len(used))))
    return res


def bench_eval(T, I, sc):
    """netsu_bench.evaluate's numbers from the fold_fits scores (netsu_tte.bench_eval; equal to netsu_bench.evaluate)."""
    return tt.bench_eval(T, I, sc, lambda f: (f['inner'], f['test']))


def same_result(a, b):
    """Two bench results are the same: held-out scores, alerts, matched alerts and every metric."""
    return (np.allclose(a['oof'], b['oof'], rtol=0, atol=1e-12, equal_nan=True) and a['alerts'].equals(b['alerts'])
            and a['matched'].equals(b['matched']) and all(abs(a['metrics'][k] - b['metrics'][k]) < 1e-12 for k in a['metrics']))


def check_fit_equal(I, fold, extras, feats=FEATS):
    """fit_arm against netsu_explore.fit_bench on one inner fit with extra rows (fold 1 of `fold`'s inner split). The two
    agree exactly when the fit has at most 10,000 rows (early stopping is then off in both). Returns (equal, rows)."""
    W, pid, y = I.W, I.pid_row, I.y
    tr_p, te_p = fold
    bidx = np.flatnonzero(I.bench); tr = np.isin(pid, tr_p); trI = bidx[tr[bidx]]
    a, b = next(GroupKFold(4).split(trI, y[trI], pid[trI]))
    pa, pb = np.unique(pid[trI[a]]), np.unique(pid[trI[b]])
    n = len(a) + sum(int(np.isin(E.ppid_T, pa).sum()) for E in extras)
    m1 = fit_arm(feats, W, trI[a], extras, pa, np.r_[pb, te_p])
    m2 = nx.fit_bench('GBm', feats, W, trI[a], extras, pa, np.r_[pb, te_p])
    ho = np.isin(pid, pb)
    return bool(np.array_equal(nc._score(m1, W.loc[ho, feats]), nc._score(m2, W.loc[ho, feats]))), n


def deploy_cut(T, I, f):
    """The fold's deployable cutoff (netsu_bench.evaluate's inner cutoff), from training people's inner bench scores."""
    tr = f['tr'][I.bench]
    return float(nb.choose_cutoff(T, np.nan_to_num(np.where(tr, f['inner'][I.bench], np.nan), nan=-np.inf), tr))


def external_arm(train, test, feats, rows=None, extras=()):
    """netsu_explore.external_aug, line for line, with fit_arm (cyclists: train on every PROSPIE person and the extra
    rows of every person, cutoff set on PROSPIE only, then score the outside data with no retraining)."""
    pid, y = train.pid.values, train.y.values
    inner = np.full(len(train), np.nan)
    for a, b in GroupKFold(5).split(train, y, pid):
        m = fit_arm(feats, train, a, extras, np.unique(pid[a]), np.unique(pid[b]))
        inner[b] = nc._score(m, train.iloc[b][feats])
    thr = nb.choose_cutoff(train, inner, np.ones(len(train), bool))
    m = fit_arm(feats, train, np.arange(len(train)), extras, np.unique(pid), [])
    rows = np.ones(len(test), bool) if rows is None else np.asarray(rows, bool)
    s = np.full(len(test), -np.inf); s[rows] = nc._score(m, test.loc[rows, feats])
    return nx._ext_tail(test, s, thr, rows)


# Band on measured minutes (Netsu_08 design A)
def band_measured(I, sc):
    parts = va.fold_logic(I, sc)
    tier, cuts = va.band(I, parts)
    return parts, tier, va.band_metrics(I, tier, HOLD)


def stop_five_plus(I, tier):
    lead3, f3 = va._first_lead(I, tier >= 3, I.mev)
    ev = I.crosses
    return float(np.mean(f3[ev] & (lead3[ev] >= 5))) if ev.any() else np.nan


def needless_per_session(I, tier, h=HOLD):
    """Mean number of Break soon or Stop work switch-ons (after the hold) per session without an event."""
    held = va.hold(I, tier, h); on2 = held >= 2
    on = on2 & (va._prev(I, on2.astype(int)) == 0)
    n2 = np.bincount(I.tc, weights=on.astype(float), minlength=I.n)
    return float(n2[~I.crosses].mean()) if (~I.crosses).any() else np.nan


# Part B
def assemble(t, sc, key):
    """Held-out scores for every row of a Part B table: each row scored by the one fold whose test people hold its
    original person. Raises if a row is scored twice or never."""
    s = np.full(len(t), np.nan)
    for f in sc:
        x = f['other'][key]; r = ~np.isnan(x)
        assert np.isnan(s[r]).all(), 'a Part B row was scored by two folds'
        s[r] = x[r]
    assert not np.isnan(s).any(), 'a Part B row was not scored'
    return s


def partb_bench(t, s):
    """Matched-80% false alarms and warned, and AUROC, on one Part B table (all its rows held out)."""
    rows = np.ones(len(t), bool)
    thr = nb.choose_cutoff(t, s, rows)
    am = nb.first_alerts(t, s, thr, rows)
    c, x = am[am.crosses], am[~am.crosses]
    return dict(metrics={'AUROC': float(roc_auc_score(t.y.values, s)) if t.y.nunique() > 1 else np.nan,
                         'False alarms (matched 80%)': float(x.fired.mean()) if len(x) else np.nan,
                         'Warned 15+ min at the matched cutoff': float((c.lead >= 15).mean()) if len(c) else np.nan,
                         'Event sessions': len(c), 'Sessions without event': len(x), 'Rows': len(t)}, matched=am)


def partb_band(I, I8, sc, parts, key):
    """Netsu_08 design A on Part B minutes. Per fold, every setting comes from that fold's measured training people
    (netsu_alerts_v2.fold_logic): calibration (refitted exactly as netsu_alerts_v2.fold_parts does), smoothing setting,
    and the Attention, Break soon and Stop work cutoffs. Applied to the test people's simulated minutes."""
    tier = np.zeros(len(I8.tc), int)
    for f, p in zip(sc, parts):
        raw = f['other'][key]; rows = ~np.isnan(raw)
        if not rows.any():
            continue
        iso = va.calibrator(np.where(f['tr'], f['inner'], np.nan), I.y)
        s = va.transform(I8, va.PICKED, p['cfg'], raw, va.calibrate(iso, raw))
        c = {'Attention': min(p['cut_att'], p['cut_break']), 'Break soon': p['cut_break'],
             'Stop work': max(p['cut_stop'], p['cut_break'])}         # as netsu_alerts_v2.band at the 80% target
        s = np.nan_to_num(s, nan=-np.inf); t = np.zeros(len(s), int)
        for lvl, name in enumerate(va.TIERS[1:], start=1):
            t = np.where(s >= c[name], lvl, t)
        tier[rows] = t[rows]
    seen = np.zeros(len(I8.tc), bool)
    for f in sc:
        seen |= ~np.isnan(f['other'][key])
    assert seen.all(), 'a Part B band minute was not scored'
    return tier


def band_summary(I8, tier):
    m = va.band_metrics(I8, tier, HOLD)
    return {'Needless alerts per 8-hour shift, sessions without event': m['Needless alerts per shift'],
            'Needless alerts per session without event (mean)': needless_per_session(I8, tier),
            'Sessions without event with Break soon or Stop': m['False alarms per session (whole session)'],
            'Warned 15+ min (Break soon)': m['Warned 15+ min'],
            'Stop work: median min before event': m['Stop work: median min before event'],
            'Stop work 5+ min before event': stop_five_plus(I8, tier),
            'Stop work within 10 min of event': m['Stop work within 10 min of event'],
            'Buzzes per hour, sessions without event': m['Buzzes per hour, sessions without event'],
            'Buzzes per hour, event sessions': m['Buzzes per hour, event sessions'],
            'Event sessions': m['Event sessions'], 'Sessions without event': m['Sessions without event'],
            'Hours without event': m['Hours without event']}


# Leak test
def perturb_minutes(d, people, by='pid'):
    """Netsu_12a's leak-test change, on the minute data of `people` only: heart rate +25 bpm, wrist skin +1 C, air -3 C,
    humidity +10 points, core +0.6 C (so many of their sessions change their answer)."""
    d = d.copy(); m = d[by].isin(people).values
    d.loc[m, 'hr'] += 25; d.loc[m, 'sk_lowerarm'] += 1.0; d.loc[m, 'env_t'] -= 3; d.loc[m, 'env_rh'] += 10; d.loc[m, 'core'] += 0.6
    return d


def training_side(D, f, p):
    """Every value of one fold computed from training people: inner scores on their band minutes, the deployable bench
    cutoff, the calibrated and smoothed training scores, the alert setting and the three band cutoffs, rows used."""
    tr = f['tr']
    return {'inner scores': f['inner'][tr], 'deployable cutoff': deploy_cut(D.T, D.I, f), 'band setting': str(p['cfg']),
            'band training scores': p['s_in'][tr], 'band cutoffs': [p['cut_att'], p['cut_break'], p['cut_stop']],
            'training rows': f['n_train']}


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, z) for x, z in zip(a, b))
    if isinstance(a, str):
        return a == b
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=True))


def count_values(x):
    if isinstance(x, dict):
        return sum(count_values(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(count_values(v) for v in x)
    return 1 if isinstance(x, str) else int(np.asarray(x).size)


# Cache
def cached(path, fn):
    """Load a gzip pickle if it exists, else compute and save it (written to a temporary name first)."""
    if path and os.path.exists(path):
        with gzip.open(path, 'rb') as fh:
            return pickle.load(fh)
    r = fn()
    if path:
        tmp = path + '.tmp'
        with gzip.open(tmp, 'wb') as fh:
            pickle.dump(r, fh, protocol=4)
        os.replace(tmp, path)
    return r
