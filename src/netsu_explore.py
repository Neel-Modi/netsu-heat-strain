"""netsu_explore.py: shared code for Netsu_12a and Netsu_12b (our exploratory tests).

It loads our synthetic data file and lets the usual training code add extra rows, where each extra row
stays with the PROSPIE person it came from. With no extra rows the functions here give the same answers
as netsu_bench.evaluate and netsu_tte, and the notebooks check that. It also has the band tools for
part C and the first-bout cut for part D.

Extra rows are never tested. Cutoffs and alert settings come from training people only.
"""
import os, glob, hashlib, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import netsu_core as nc, netsu_bench as nb, netsu_alerts_v2 as va, netsu_tte as tt
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

S = nc.SEED
FEATS = va.FEATS                                   # the 17 inputs
CYC_FEATS = nb.INPUT_SETS['Heart rate + air (9)']
EXTRA_NAME = 'Sythetic_Master-V1.csv'              # file name as it was saved in our data folder
EXTRA_MD5 = 'ba142457052f4eab30951bd0a27c56ea'     # the copy we checked on 2026-11-16, 30,140,712 bytes
EXTRA_PID_MIN = 100000                             # extra sessions carry person numbers from 100000 up
COPY, FIRE = 'SYNTHETIC_PROSPIE', 'SYNTHETIC_FIREFIGHTER'


# The extra file
def find_file(candidates, name=EXTRA_NAME, roots=(), depth=3):
    """First existing path among `candidates`, then a search by name under each root (shared drives), up to `depth`
    folders down. Returns None if not found."""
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
    h = hashlib.md5()
    with open(fn, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load_extra(fn, df):
    """Read the synthetic data file. Returns (copies, fire, checks): copies and fire in the PROSPIE minute layout (columns
    netsu_core.load_prospie gives, plus parent_trial and parent_pid = the PROSPIE session and person each row comes
    from), and a table of checks. The file's own PROSPIE rows are only compared with the MD5-checked PROSPIE file;
    they are never used."""
    X = pd.read_csv(fn, low_memory=False)
    num = [c for c in nc.COLUMNS if c != 'time'] + ['tmin']
    for c in num:
        X[c] = pd.to_numeric(X[c], errors='coerce')
    chk = []
    P = X[X.source_dataset == 'PROSPIE'].copy()
    P['trial'] = P.trial.str.replace('PROSPIE_', '', regex=False)
    P = P.sort_values(['trial', 'tmin']).reset_index(drop=True)
    same_rows = len(P) == len(df) and (P.trial.values == df.trial.values).all() and np.allclose(P.tmin.values, df.tmin.values)
    bad = {}
    if same_rows:
        for c in num:
            a, b = P[c].values.astype(float), df[c].values.astype(float)
            d = ~((np.isnan(a) & np.isnan(b)) | np.isclose(a, b, rtol=0, atol=1e-6))   # the CSV stores values as text
            if d.any():
                bad[c] = int(d.sum())
    chk.append(['Rows by source', '; '.join(f'{k} {v:,}' for k, v in X.source_dataset.value_counts().items())])
    chk.append(["File's PROSPIE rows against the MD5-checked PROSPIE file",
                ('same rows, same values in all ' + str(len(num)) + ' columns (to 1e-6)' if (same_rows and not bad) else
                 'rows differ' if not same_rows else 'differ in ' + ', '.join(f'{k} ({v})' for k, v in bad.items()))
                + ' (not used: measured rows always come from the checked file)'])
    out = {}
    for src in (COPY, FIRE):
        g = X[X.source_dataset == src].copy()
        g['parent_trial'] = g.parent_trial.str.replace('PROSPIE_', '', regex=False)
        g['parent_pid'] = g.parent_trial.str.split('_').str[0].astype(int)
        g = g[num + ['trial', 'parent_trial', 'parent_pid']].sort_values(['trial', 'tmin']).reset_index(drop=True)
        assert (g.pid >= EXTRA_PID_MIN).all() and g.parent_trial.isin(df.trial.unique()).all()
        out[src] = g
    C, F = out[COPY], out[FIRE]
    # copies against their parent sessions
    m = C.merge(df.rename(columns={'trial': 'parent_trial'}), on=['parent_trial', 'tmin'], how='left', suffixes=('', '_p'))
    keep = ['cond', 'event', 'workrest', 'solar', 'speed', 'grade', 'clothing', 'sex', 'age', 'mass', 'height', 'acclim', 'rmssd_s']
    same = [c for c in keep if np.allclose(m[c].values.astype(float), m[c + '_p'].values.astype(float), equal_nan=True)]
    corr = {c: np.corrcoef(m[c][m[c].notna() & m[c + '_p'].notna()], m[c + '_p'][m[c].notna() & m[c + '_p'].notna()])[0, 1]
            for c in ['core', 'hr', 'sk_lowerarm', 'env_t']}
    chk.append(['Copies', f"{C.trial.nunique()} sessions, {C.pid.nunique()} new person numbers (one per session), "
                          f"{C.parent_trial.nunique()} parent sessions of {C.parent_pid.nunique()} measured people; "
                          f"{int((m.cond_p.notna()).sum()):,} of {len(m):,} minutes match a parent minute"])
    chk.append(['Copies: unchanged from the parent', ', '.join(same) + (' (all event codes kept)' if 'event' in same else '')])
    chk.append(['Copies: correlation with the parent', ', '.join(f'{k} {v:.3f}' for k, v in corr.items())])
    mf = F.merge(df[['trial', 'tmin', 'hr', 'sk_lowerarm', 'env_t', 'env_rh']].rename(columns={'trial': 'parent_trial'}),
                 on=['parent_trial', 'tmin'], how='left', suffixes=('', '_d'))
    borrowed = all(np.allclose(mf[c].values.astype(float), mf[c + '_d'].values.astype(float), equal_nan=True)
                   for c in ['hr', 'sk_lowerarm', 'env_t', 'env_rh'])
    peak = F.groupby('trial').core.max()
    chk.append(['Firefighter sessions', f"{F.trial.nunique()} sessions of {int(F.tmin.max()) + 1} min, donors: "
                f"{F.parent_trial.nunique()} PROSPIE sessions of {F.parent_pid.nunique()} people; heart rate, wrist skin, air and "
                f"humidity {'equal to the donor session' if borrowed else 'NOT equal to the donor session'}; peak core "
                f"{peak.min():.2f} to {peak.max():.2f} C ({int((peak >= nc.THRESH).sum())} reach 38.5 C); event codes "
                f"{sorted(int(e) for e in F.event.dropna().unique())}"])
    return C, F, pd.DataFrame(chk, columns=['Check', 'Result'])


class Extra:
    """One block of extra training sessions: bench rows (T), band minutes (W, I) and M1 answers (Y), each row with its
    parent person. `name` is for tables. Sessions that end with no labelled row are counted in `dropped`."""
    def __init__(self, name, d):
        self.name = name
        self.T = nb.make_table(d, 'new', 'session')
        self.W = va.build_window(d)
        self.I = va.Index(self.W)
        self.Y = tt.horizon_labels(self.I)
        self.ppid_T = self.T.parent_pid.values.astype(int)
        self.ppid_W = self.W.parent_pid.values.astype(int)
        self.sessions = d.trial.nunique()
        self.dropped = self.sessions - self.T.trial.nunique()
        assert (self.T.pid.values >= EXTRA_PID_MIN).all()

    def facts(self):
        s = self.T.groupby('trial').crosses.first().astype(bool)
        return {'Sessions': self.sessions, 'Sessions with no labelled minute (dropped)': self.dropped,
                'Bench rows': len(self.T), 'Event / no-event sessions': f'{int(s.sum())} / {int((~s).sum())}',
                'M1 rows (minute x horizon)': int(sum((~np.isnan(self.Y[h])).sum() for h in tt.HORIZONS)),
                'Parent people': len(np.unique(self.ppid_T))}


# Fits with extra rows
class Ledger:
    """Counts extra rows used and checks rule 4a: no fit sees an extra row whose parent person is held out."""
    def __init__(self):
        self.rows, self.fits = 0, 0

    def add(self, n):
        self.rows += int(n); self.fits += 1


LEDGER = Ledger()


def _extra_bench(extras, people, forbid, feats):
    parts, ys = [], []
    for E in extras:
        k = np.isin(E.ppid_T, people)
        assert not np.isin(E.ppid_T[k], forbid).any(), 'rule 4a: an extra row of a held-out person reached training'
        parts.append(E.T.loc[k, feats]); ys.append(E.T.y.values[k]); LEDGER.add(k.sum())
    return parts, ys


def fit_bench(kind, feats, t, idx, extras=(), people=None, forbid=()):
    """Fit on table rows idx of t, plus the extra bench rows whose parent person is in `people`."""
    X, y = t.iloc[idx][feats], t.y.values[idx]
    if extras:
        assert not np.isin(people, forbid).any()
        parts, ys = _extra_bench(extras, people, forbid, feats)
        X = pd.concat([X] + parts, ignore_index=True); y = np.concatenate([y] + ys)
    return nb.make_model(kind, feats).fit(X, y)


def evaluate_aug(t, feats, kind, folds, extras=(), keep=False):
    """netsu_bench.evaluate, line for line, with extra training rows (see fit_bench). Folds may give a subset of
    training people (learning curve). The inner split and every cutoff use the measured training rows only.
    keep: also return per fold the training-side values (inner scores on training rows, cutoff) for the leak test."""
    assert (t.pid.values < EXTRA_PID_MIN).all(), 'rule 4c: the test table must hold measured PROSPIE rows only'
    pid, y = t.pid.values, t.y.values
    oof = np.full(len(t), np.nan); al = []; on = np.zeros(len(t), bool); side = []
    for tr_p, te_p in folds:
        tr, te = np.isin(pid, tr_p), np.isin(pid, te_p)
        trI = np.flatnonzero(tr); inner = np.full(len(t), np.nan)
        for a, b in GroupKFold(4).split(trI, y[trI], pid[trI]):
            pa, pb = np.unique(pid[trI[a]]), np.unique(pid[trI[b]])
            m = fit_bench(kind, feats, t, trI[a], extras, pa, np.r_[pb, te_p])
            inner[trI[b]] = nc._score(m, t.iloc[trI[b]][feats])
        thr = nb.choose_cutoff(t, np.nan_to_num(inner, nan=-np.inf), tr)
        m = fit_bench(kind, feats, t, trI, extras, np.unique(pid[trI]), te_p)
        oof[te] = nc._score(m, t.loc[te, feats])
        on[te] = oof[te] >= thr
        al.append(nb.first_alerts(t, np.nan_to_num(oof, nan=-np.inf), thr, te))
        if keep:
            side.append(dict(inner=inner[tr].copy(), thr=float(thr)))
    tested = ~np.isnan(oof)
    a = pd.concat(al, ignore_index=True)
    r = {'AUROC': roc_auc_score(y[tested], oof[tested]), **nb.summarise(a),
         'Time on alert, sessions without event': on[tested & ~t.crosses.values.astype(bool)].mean()}
    am = nb.first_alerts(t, np.nan_to_num(oof, nan=-np.inf), nb.choose_cutoff(t, np.nan_to_num(oof, nan=-np.inf), tested), tested)
    r['False alarms (matched 80%)'] = am[~am.crosses].fired.mean()
    out = dict(metrics=r, oof=oof, alerts=a, matched=am)
    if keep:
        out['side'] = side
    return out


def fit_m1_aug(I, Y, mask, extras=(), people=None, forbid=(), feats=FEATS):
    """netsu_tte.fit_m1, plus the extra M1 rows whose parent person is in `people` (their sessions keep their own
    weights: every session of a horizon sums to the same weight, yes and no answers balanced, over all rows)."""
    X, y, s, hh = tt.stack(I, Y, mask, feats)
    if extras:
        assert not np.isin(people, forbid).any()
        Xs, ys, ss, hs = [X], [y], [s], [hh]
        for j, E in enumerate(extras):
            k = np.isin(E.ppid_W, people)
            assert not np.isin(E.ppid_W[k], forbid).any(), 'rule 4a: an extra row of a held-out person reached training'
            if k.any():
                Xa, ya, sa, ha = tt.stack(E.I, E.Y, k, feats)
                Xs.append(Xa); ys.append(ya); ss.append(sa + 100000 * (j + 1)); hs.append(ha); LEDGER.add(len(ya))
        X = pd.concat(Xs, ignore_index=True); y, s, hh = np.concatenate(ys), np.concatenate(ss), np.concatenate(hs)
    return tt.make_m1(feats).fit(X, y, sample_weight=tt.weights(y, s, hh))


def m1_scores_aug(I, Y, folds, extras=(), feats=FEATS, test_h=tt.HORIZONS, inner_h=tt.CAL_H):
    """netsu_tte.split_scores_m1, line for line, with extra training rows. Equal to it with no extra rows."""
    assert (I.pid_row < EXTRA_PID_MIN).all(), 'rule 4c: the test table must hold measured PROSPIE rows only'
    pid = I.pid_row; bidx = np.flatnonzero(I.bench); res = []
    for tr_p, te_p in folds:
        tr, te = np.isin(pid, tr_p), np.isin(pid, te_p)
        trI = bidx[tr[bidx]]
        inner = {h: np.full(len(pid), np.nan) for h in inner_h}
        for a, b in GroupKFold(4).split(trI, I.y[trI], pid[trI]):
            pa, pb = np.unique(pid[trI[a]]), np.unique(pid[trI[b]])
            m = fit_m1_aug(I, Y, np.isin(pid, pa), extras, pa, np.r_[pb, te_p], feats)
            ho = np.isin(pid, pb)
            for h in inner_h:
                inner[h][ho] = tt.score_m1(m, I, ho, h, feats)
        m = fit_m1_aug(I, Y, tr, extras, np.asarray(tr_p), te_p, feats)
        test = {}
        for h in test_h:
            test[h] = np.full(len(pid), np.nan); test[h][te] = tt.score_m1(m, I, te, h, feats)
        res.append(dict(tr=tr, te=te, inner=inner, test=test))
    return res


def m1_bench(T, I, sc):
    """M1's 30-minute answer through the bench maths (netsu_tte.bench_eval)."""
    return tt.bench_eval(T, I, sc, lambda f: (f['inner'][tt.BREAK_H], f['test'][tt.BREAK_H]))


def same_scores(a, b):
    """Two lists of per-fold score dicts (netsu_alerts_v2 / netsu_tte layout) hold identical values."""
    for f, g in zip(a, b):
        for k in ('inner', 'test'):
            x, z = f[k], g[k]
            if isinstance(x, dict):
                if set(x) != set(z) or not all(np.array_equal(x[h], z[h], equal_nan=True) for h in x):
                    return False
            elif not np.array_equal(x, z, equal_nan=True):
                return False
    return len(a) == len(b)


# Outside test (cyclists) with extra rows
def _ext_tail(test, s, thr, rows):
    """The scoring part of netsu_bench.external_test, unchanged."""
    a = nb.first_alerts(test, s, thr, rows)
    am = nb.first_alerts(test, s, nb.choose_cutoff(test, s, rows), rows)
    yt = test.y.values[rows]
    x = a[~a.crosses]
    tt_ = test[rows].assign(_s=s[rows])
    within = [roc_auc_score(g.y, g._s) for _, g in tt_.groupby('trial') if g.y.nunique() > 1]
    r = {'AUROC': roc_auc_score(yt, s[rows]) if len(np.unique(yt)) > 1 else np.nan,
         'AUROC within each person': float(np.mean(within)) if within else np.nan, 'People with both answers': len(within),
         **nb.summarise(a), 'False alarms (matched 80%)': am[~am.crosses].fired.mean(),
         'Sessions without event alerted': f'{int(x.fired.sum())} of {len(x)}'}
    return dict(metrics=r, scores=s, alerts=a, matched=am, cutoff=thr)


def external_aug(train, test, feats, kind, rows=None, extras=()):
    """netsu_bench.external_test, line for line, with extra training rows. Equal to it with no extra rows."""
    pid, y = train.pid.values, train.y.values
    inner = np.full(len(train), np.nan)
    for a, b in GroupKFold(5).split(train, y, pid):
        m = fit_bench(kind, feats, train, a, extras, np.unique(pid[a]), np.unique(pid[b]))
        inner[b] = nc._score(m, train.iloc[b][feats])
    thr = nb.choose_cutoff(train, inner, np.ones(len(train), bool))
    m = fit_bench(kind, feats, train, np.arange(len(train)), extras, np.unique(pid), [])
    rows = np.ones(len(test), bool) if rows is None else np.asarray(rows, bool)
    s = np.full(len(test), -np.inf); s[rows] = nc._score(m, test.loc[rows, feats])
    return _ext_tail(test, s, thr, rows)


def external_m1(T, I, Y, test, feats, rows=None, extras=()):
    """The same outside test for M1 (inputs `feats` + the horizon): inner 5-fold split of PROSPIE people as
    netsu_bench.external_test, cutoff on PROSPIE from the 30-min answer, then the cyclists' 30-min answer."""
    pid, y = T.pid.values, T.y.values
    bidx = np.flatnonzero(I.bench)
    inner = np.full(len(T), np.nan)
    for a, b in GroupKFold(5).split(T, y, pid):
        pa, pb = np.unique(pid[a]), np.unique(pid[b])
        m = fit_m1_aug(I, Y, np.isin(I.pid_row, pa), extras, pa, pb, feats)
        mk = np.zeros(len(I.tc), bool); mk[bidx[b]] = True
        inner[b] = tt.score_m1(m, I, mk, tt.BREAK_H, feats)
    thr = nb.choose_cutoff(T, inner, np.ones(len(T), bool))
    m = fit_m1_aug(I, Y, np.ones(len(I.tc), bool), extras, np.unique(pid), [], feats)
    rows = np.ones(len(test), bool) if rows is None else np.asarray(rows, bool)
    s = np.full(len(test), -np.inf)
    s[rows] = m.predict_proba(test.loc[rows, feats].assign(**{tt.HCOL: float(tt.BREAK_H)}))[:, 1]
    return _ext_tail(test, s, thr, rows)


# Part B: training size
def size_folds(folds, size, seed):
    """Keep `size` training people in each fold (all if size is None), drawn without replacement from that fold's
    training people with a fixed seed per fold. Sizes are nested: the first 8 of a draw are inside its first 16."""
    out = []
    for f, (tr_p, te_p) in enumerate(folds):
        p = np.random.default_rng(seed * 100 + f).permutation(np.sort(tr_p))
        out.append((np.sort(p[:size]) if size else np.sort(tr_p), te_p))
    return out


# Part C: band at other targets, needless switch-ons
def cuts_design_a(I, p, share):
    """Design A cutoffs as netsu_alerts_v2.band (Break soon set on training people at `share` warned 15+ min)."""
    brk = p['cut_break'] if abs(share - 0.80) < 1e-9 else va.cutoff(I, p['s_in'], p['tr'], event='ev', lead=15, share=share)
    return {'Attention': min(p['cut_att'], brk), 'Break soon': brk, 'Stop work': max(p['cut_stop'], brk)}


def cuts_m1(I, p, share):
    """M1 cutoffs as netsu_tte.band_m1: Break soon on the 30-min answer at `share`; Stop work keeps its own cutoff on
    the 10-min answer (80% of event sessions 5+ min ahead)."""
    brk = p['cut_break'] if abs(share - 0.80) < 1e-9 else va.cutoff(I, p['s_in'], p['tr'], event='ev', lead=15, share=share)
    return {'Attention': min(p['cut_att'], brk), 'Break soon': brk, 'Stop work': p['cut_stop']}


def tier_of(p, c, kind, side='te'):
    s = np.nan_to_num(p['s_' + side], nan=-np.inf)
    t = np.where(s >= c['Attention'], 1, 0)
    t = np.where(s >= c['Break soon'], 2, t)
    if kind == 'M1':
        s10 = np.nan_to_num(p['s10_' + side], nan=-np.inf)
        return np.where(s10 >= c['Stop work'], 3, t)
    return np.where(s >= c['Stop work'], 3, t)


def band_at(I, parts, kind, shares):
    """Tier each minute of every held-out person; shares = one Break soon target per fold."""
    tier = np.zeros(len(I.tc), int); cuts = []
    for p, sh in zip(parts, shares):
        c = (cuts_m1 if kind == 'M1' else cuts_design_a)(I, p, sh)
        tier[p['te']] = tier_of(p, c, kind)[p['te']]; cuts.append(c)
    return tier, cuts


def held_on(I, tier, h, lvl=2):
    """= netsu_alerts_v2.hold(I, tier, h) >= lvl, by running sums (fast; checked against the engine)."""
    on = (tier >= lvl).astype(np.int64)
    if h <= 1:
        return on.astype(bool)
    cs = np.cumsum(on); idx = np.arange(len(on)); lo = np.maximum(idx - h + 1, I.starts[I.tc])
    win = cs - np.where(lo > 0, cs[np.maximum(lo - 1, 0)], 0)
    return win > 0


def needless_onsets(I, tier, h):
    """Break soon or Stop work switching on (after the hold) per session: the engine's needless count."""
    hd = held_on(I, tier, h)
    on = hd & (va._prev(I, hd.astype(int)) == 0)
    return np.bincount(I.tc, weights=on.astype(float), minlength=I.n)


def per_hour(I, n, sel):
    return float(n[sel].sum() / (I.minutes[sel].sum() / 60))


GRID = tuple(np.round(np.arange(0.30, 0.951, 0.05), 2))      # Break soon targets the budget rule may pick from


def pick_under_budget(I, p, kind, budgets, h, grid=GRID):
    """On training people only: the highest Break soon target in `grid` whose needless switch-ons per hour of band time
    in training sessions without an event stay at or under each budget (the lowest target if none does).
    Returns ({budget: target}, {target: rate})."""
    sess = np.zeros(I.n, bool); sess[np.unique(I.tc[p['tr']])] = True
    sel = sess & ~I.crosses
    rate = {}
    for sh in grid:
        c = (cuts_m1 if kind == 'M1' else cuts_design_a)(I, p, sh)
        t = np.where(p['tr'], tier_of(p, c, kind, 'in'), 0)
        rate[sh] = per_hour(I, needless_onsets(I, t, h), sel)
    pick = {}
    for bgt in budgets:
        ok = [sh for sh in grid if rate[sh] <= bgt + 1e-12]
        pick[bgt] = max(ok) if ok else min(grid)
    return pick, rate


def session_alerts(I, tier, h):
    """Per session, in the layout netsu_tte.boot_range reads: fired = any Break soon or Stop (after the hold) over the
    whole session; lead = minutes before the event of the first Break soon (as band_metrics' warned 15+ min)."""
    any2 = np.bincount(I.tc, weights=held_on(I, tier, h).astype(float), minlength=I.n) > 0
    lead2, _ = va._first_lead(I, tier >= 2, I.mev)
    return pd.DataFrame({'trial': I.trials, 'pid': I.pid, 'crosses': I.crosses, 'fired': any2,
                         'lead': np.where(I.crosses, lead2, 0.0)})


# Part D: first work bout
def first_bout_df(df):
    """PROSPIE cut at the start of rest 2 (event 7) in every session. netsu_bench.make_table on it equals
    make_table(df, 'new', 'first_bout') (checked in the notebook), and the band and M1 code then run unchanged."""
    out = []
    for _, g in df.groupby('trial', sort=False):
        r2 = np.flatnonzero(g.event.values == 7)
        out.append(g.iloc[:r2[0]] if len(r2) else g)
    return pd.concat(out).reset_index(drop=True)


def add_hrv(df):
    """Heart-rate variability inputs from PROSPIE's software series (RMSSD and SDRR), carried forward at most 5 min
    within a session as the other sensors are. Missing where the series does not exist (the model reads it as missing)."""
    d = df.copy()
    for c in ('rmssd_s', 'sdrr_s'):
        d[c + '_f'] = d.groupby('trial')[c].transform(lambda v: v.ffill(limit=5))
    return d


def code_tag(files, extra=''):
    return hashlib.sha256(b''.join(open(f, 'rb').read() for f in files)).hexdigest()[:12] + (' ' + extra if extra else '')
