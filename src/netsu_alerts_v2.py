"""netsu_alerts_v2.py: the band's alert logic on the final test setup (Netsu_08).

This is our alert logic from Netsu_06 moved onto netsu_bench.py. The score is calibrated and smoothed,
and it has to stay above a cutoff for a few minutes in a row before an alert goes off. The four alert
levels come from one score with three cutoffs, plus Buddy check when Stop work stays on.

It also counts what the wearer would feel over the whole session, such as needless alerts per 8-hour
shift. We split by person and pick every setting and cutoff on training people only.
"""
import os, pickle, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import netsu_core as nc, netsu_bench as nb
from sklearn.model_selection import GroupKFold
from sklearn.isotonic import IsotonicRegression

S = nc.SEED
FEATS = nb.INPUT_SETS['No schedule (17)']
KINDS = nb.KINDS                                   # Reached 38.5, Stopped (could not go on), Near miss, Clearly safe
NEAR, SAFE = KINDS[2], KINDS[3]
TIERS = ['None', 'Attention', 'Break soon', 'Stop work']
MODELS = {'GBm': 'Gradient boosting, monotone', 'B4': 'B4 logistic regression', 'B1': 'B1 site heat-index rule'}
SHIFT_H = 8                                        # hours in a shift
TARGET_PER_SHIFT = 1.0                             # our target: under 1 needless alert per shift
REF_2BCOOL_PER_H = 0.12                            # 2B-Cool, false alarms per hour after its alert logic (context only)

# Each tier's cutoff (set on training people): warn `share` of the sessions that reach `event` at least `lead` min ahead.
#   event 'ev'  = the new-bench event (core 38.5 C, or the session stopped)
#   event '380' = core at or above 38.0 C, or the session stopped (whichever comes first)
TIER_RULE = {'Attention': dict(event='380', lead=15, share=0.80),
             'Break soon': dict(event='ev', lead=15, share=0.80),
             'Stop work': dict(event='ev', lead=5, share=0.80)}


# Data
def build_window(df):
    """One row per minute from minute 10 until the event (or the session end). in_bench = minutes with a known
    answer, the same rows as netsu_bench.make_table(df, 'new', 'session'), in the same order."""
    lab = nb.add_labels(df, 'new', 'session')
    full = pd.concat([nc.build_inputs(g) for _, g in lab.groupby('trial', sort=False)])
    out = []
    for _, g in full.groupby('trial', sort=False):
        core, t = g.core.values, g.tmin.values
        i38 = np.flatnonzero(core >= 38.0)
        t38 = t[i38[0]] if len(i38) else np.nan
        t_ev = t[0] + g.mins_to_cross.values[0]            # mins_to_cross = event time minus now (NaN if no event)
        t380 = np.nanmin([t38, t_ev]) if (np.isfinite(t38) or np.isfinite(t_ev)) else np.nan
        out.append(g.assign(t380=t380, mins_to_380=t380 - t))
    full = pd.concat(out)
    keep = (full.tmin >= 10) & ~(full.crosses.astype(bool) & (full.mins_to_cross <= 0))
    W = full[keep].sort_values(['trial', 'tmin']).reset_index(drop=True)
    W['in_bench'] = W.y.notna()
    W['imperm'] = W.trial.map(df.groupby('trial').clothing.first().eq(2))   # impermeable suit (reported only, never an input)
    W['tc'] = pd.factorize(W.trial)[0]
    return W


class Index:
    """Session blocks of the window table, for fast per-session maths."""
    def __init__(self, W):
        self.W = W
        self.tc = W.tc.values
        self.starts = np.r_[0, np.flatnonzero(np.diff(self.tc)) + 1]
        self.n = len(self.starts)
        self.trials = W.trial.values[self.starts]
        self.pid = W.pid.values[self.starts]
        self.crosses = W.crosses.values[self.starts].astype(bool)
        self.kind = W.kind.values[self.starts]
        self.imperm = W.imperm.values[self.starts].astype(bool)
        self.reach380 = np.isfinite(W.t380.values[self.starts])
        self.bench = W.in_bench.values
        self.mev = W.mins_to_cross.values
        self.m380 = W.mins_to_380.values
        self.y = W.y.values
        self.pid_row = W.pid.values
        self.minutes = np.bincount(self.tc, minlength=self.n)


def check_against_bench(I, t):
    """The bench rows of the window must be the netsu_bench table, row for row."""
    B = I.W[I.bench]
    assert len(B) == len(t) and (B.trial.values == t.trial.values).all() and np.allclose(B.tmin.values, t.tmin.values)
    assert np.array_equal(B.y.values, t.y.values)
    return True


# Models and scores
def feats_for(kind):
    return ['wbgt_site'] if kind == 'B1' else FEATS


def make_model(kind):
    if kind == 'B1':
        return nc.Rule('wbgt_site')                 # site heat index for the condition; no learning
    return nb.make_model(kind, FEATS)


def split_scores(I, folds, kind):
    """For each outer fold: scores for every window minute of the held-out people (model trained on the rest), and
    inner out-of-fold scores for every window minute of the training people (for choices made on training people).
    Training rows and the inner split are exactly those of netsu_bench.evaluate."""
    W, pid, y, F = I.W, I.pid_row, I.y, feats_for(kind)
    bidx = np.flatnonzero(I.bench)
    res = []
    for tr_p, te_p in folds:
        tr, te = np.isin(pid, tr_p), np.isin(pid, te_p)
        trI = bidx[tr[bidx]]                                 # training bench rows, in bench-table order
        inner = np.full(len(W), np.nan)
        for a, b in GroupKFold(4).split(trI, y[trI], pid[trI]):   # inner split by person
            m = make_model(kind).fit(W.iloc[trI[a]][F], y[trI[a]])
            ho = np.isin(pid, np.unique(pid[trI[b]]))
            inner[ho] = nc._score(m, W.loc[ho, F])
        m = make_model(kind).fit(W.iloc[trI][F], y[trI])
        test = np.full(len(W), np.nan); test[te] = nc._score(m, W.loc[te, F])
        res.append(dict(tr=tr, te=te, inner=inner, test=test))
    return res


def cached(path, fn):
    if path and os.path.exists(path):
        return pickle.load(open(path, 'rb'))
    r = fn()
    if path:
        pickle.dump(r, open(path, 'wb'))
    return r


def score_split(I, folds, kinds, path=None):
    """All risk scores for one split of people, for each model kind (cached to `path`). The heavy step."""
    return cached(path, lambda: {k: split_scores(I, folds, k) for k in kinds})


# Calibration and alert logic (causal: current and past minutes only)
def calibrator(raw, y):
    ok = ~np.isnan(y) & ~np.isnan(raw)
    return IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(raw[ok], y[ok])


def calibrate(iso, raw):
    out = np.full(len(raw), np.nan); ok = ~np.isnan(raw); out[ok] = iso.predict(raw[ok]); return out


def _grp(I, x):
    return pd.Series(x).groupby(I.tc)


def ema(I, x, hl):
    return _grp(I, x).transform(lambda v: v.ewm(halflife=hl, adjust=False).mean()).values


def in_a_row(I, x, k):
    """Value met for k minutes in a row = rolling minimum over the last k minutes (first k-1 minutes: not yet)."""
    if k <= 1:
        return x
    return _grp(I, x).transform(lambda v: v.rolling(k, min_periods=k).min()).fillna(0.0).values


RAW, PICKED = 'Raw score', 'Smoothed + minutes in a row'
LOGIC = {RAW: [dict()], PICKED: [dict(hl=h, k=k) for h in (2, 4) for k in (2, 3)]}


def transform(I, fam, cfg, raw, cal):
    if fam == RAW:
        return raw
    return in_a_row(I, ema(I, cal, cfg['hl']), cfg['k'])


# Bench maths (equal to netsu_bench.choose_cutoff / first_alerts on bench rows)
def _tmax(I, x, mask):
    v = np.where(mask & ~np.isnan(x), x, -np.inf)
    return np.maximum.reduceat(v, I.starts)


def cutoff(I, s, rows, event='ev', lead=15, share=0.80):
    """Highest cutoff that still warns `share` of the sessions reaching `event` at least `lead` min early.
    Same 120-step search as the bench. rows = minutes of the people used to set it (bench minutes only)."""
    bench = rows & I.bench
    mins, has = (I.mev, I.crosses) if event == 'ev' else (I.m380, I.reach380)
    sess = np.zeros(I.n, bool); sess[np.unique(I.tc[bench])] = True
    M = _tmax(I, s, bench & (mins >= lead))[sess & has]
    vals = s[bench & ~np.isnan(s)]
    thr = np.quantile(vals, np.linspace(0.995, 0.05, 120))
    ok = (M[:, None] >= thr[None, :]).mean(0) >= share
    return thr[np.argmax(ok)] if ok.any() else np.quantile(vals, 0.05)


def first_alerts(I, s, thr, rows):
    """Per session (bench minutes only): did it fire, and minutes of warning before the event."""
    m = rows & I.bench & ~np.isnan(s)
    sess = np.unique(I.tc[m]); hit = np.flatnonzero(m & (s >= thr))
    ts, first = np.unique(I.tc[hit], return_index=True); fi = hit[first]
    d = pd.DataFrame({'tc': sess, 'trial': I.trials[sess], 'pid': I.pid[sess], 'crosses': I.crosses[sess],
                      'kind': I.kind[sess]}).set_index('tc')
    d['fired'] = False; d.loc[ts, 'fired'] = True
    d['lead'] = 0.0; d.loc[ts, 'lead'] = np.nan_to_num(I.mev[fi]); d.loc[~d.crosses, 'lead'] = 0.0
    return d.reset_index()


def bench_summary(a):
    c, x = a[a.crosses], a[~a.crosses]
    return {'Warned 15+ min': (c.lead >= 15).mean(), 'False alarms': x.fired.mean()}


# Per fold: calibration, logic choice, tier scores
def fold_parts(I, f):
    """Raw and calibrated scores for one outer fold (calibration fitted on training people only)."""
    iso = calibrator(np.where(f['tr'], f['inner'], np.nan), I.y)
    return dict(raw_in=f['inner'], raw_te=f['test'], cal_in=calibrate(iso, f['inner']), cal_te=calibrate(iso, f['test']))


def fold_logic(I, sc, fam=PICKED):
    """For each fold: pick the logic setting with the fewest false alarms on training people (Break soon rule), and
    keep the transformed scores for training and held-out people. Returns a list of per-fold dicts."""
    out = []
    for f in sc:
        fp = fold_parts(I, f); best = None
        for cfg in LOGIC[fam]:
            s_in = transform(I, fam, cfg, fp['raw_in'], fp['cal_in'])
            c = cutoff(I, s_in, f['tr'], **TIER_RULE['Break soon'])
            fa = first_alerts(I, s_in, c, f['tr']).pipe(lambda a: a[~a.crosses].fired.mean())
            if best is None or fa < best[0] - 1e-12:
                best = (fa, cfg, c, s_in)
        _, cfg, c, s_in = best
        s_te = transform(I, fam, cfg, fp['raw_te'], fp['cal_te'])
        out.append(dict(tr=f['tr'], te=f['te'], cfg=cfg, cut_break=c, s_in=s_in, s_te=s_te,
                        cut_att=cutoff(I, s_in, f['tr'], **TIER_RULE['Attention']),
                        cut_stop=cutoff(I, s_in, f['tr'], **TIER_RULE['Stop work'])))
    return out


def single_alert_check(I, parts):
    """One alert at the Break soon cutoff, bench minutes only: the Netsu_07 way of counting (for the bench check)."""
    a = pd.concat([first_alerts(I, p['s_te'], p['cut_break'], p['te']) for p in parts], ignore_index=True)
    return bench_summary(a)


def band(I, parts, share=0.80):
    """Design A: one score, three cutoffs. Break soon cutoff set on training people for `share` warned 15+ min.
    Returns the tier each minute (0 None ... 3 Stop work) for every person, scored while held out, and the cutoffs."""
    tier = np.zeros(len(I.tc), int); cuts = []
    for p in parts:
        brk = p['cut_break'] if abs(share - 0.80) < 1e-9 else cutoff(I, p['s_in'], p['tr'], event='ev', lead=15, share=share)
        c = {'Attention': min(p['cut_att'], brk), 'Break soon': brk, 'Stop work': max(p['cut_stop'], brk)}
        s = np.nan_to_num(p['s_te'], nan=-np.inf); t = np.zeros(len(s), int)
        for lvl, name in enumerate(TIERS[1:], start=1):
            t = np.where(s >= c[name], lvl, t)
        tier[p['te']] = t[p['te']]; cuts.append(c)
    return tier, cuts


# What the wearer feels
def hold(I, tier, h):
    """Hold rule: a tier stays on until the risk has been under its cutoff for h minutes (tiers go up at once)."""
    if h <= 1:
        return tier
    return _grp(I, tier.astype(float)).transform(lambda v: v.rolling(h, min_periods=1).max()).values.astype(int)


def run_length(I, on):
    """Minutes in a row that `on` has been true (resets each session)."""
    on = pd.Series(np.asarray(on, int)); new = (on == 0) | (pd.Series(I.tc).diff() != 0)
    return on.groupby(new.cumsum()).cumsum().values


def _prev(I, x, fill=0):
    p = np.r_[fill, x[:-1]]; p[I.starts] = fill; return p


def _first_lead(I, mask, mins):
    """Per session: minutes before the event at the first minute `mask` is true (0 if never)."""
    idx = np.flatnonzero(mask)
    ts, first = np.unique(I.tc[idx], return_index=True)
    lead = np.zeros(I.n); lead[ts] = np.nan_to_num(mins[idx[first]])
    fired = np.zeros(I.n, bool); fired[ts] = True
    return lead, fired


def band_metrics(I, tier, h=10, buddy=(2, 5), sel=None):
    """Scorecard for one band. tier = tier before the hold (0 to 3). sel = sessions to include (default all).
    Needless alerts = Break soon or Stop work switching on (from a lower tier) in sessions without an event,
    counted over the whole session and pooled: total onsets / total hours, times 8."""
    sel = np.ones(I.n, bool) if sel is None else np.asarray(sel, bool)
    held = hold(I, tier, h)
    on2, on3 = held >= 2, held >= 3
    on2_on = on2 & (_prev(I, on2.astype(int)) == 0)
    on3_on = on3 & (_prev(I, on3.astype(int)) == 0)
    up = held > _prev(I, held)
    cnt = lambda x: np.bincount(I.tc, weights=x.astype(float), minlength=I.n)
    n2, n3, nup, t2 = cnt(on2_on), cnt(on3_on), cnt(up), cnt(on2)
    hrs = I.minutes / 60
    any2, any2_b = cnt(on2) > 0, cnt(on2 & I.bench) > 0
    lead2, _ = _first_lead(I, tier >= 2, I.mev)
    lead3, f3 = _first_lead(I, tier >= 3, I.mev)
    ev, nev = sel & I.crosses, sel & ~I.crosses
    near, safe = nev & (I.kind == NEAR), nev & (I.kind == SAFE)
    rate = lambda x, m: SHIFT_H * x[m].sum() / hrs[m].sum() if hrs[m].sum() > 0 else np.nan
    mean = lambda x: float(np.mean(x)) if len(x) else np.nan
    med = lambda x: float(np.median(x)) if len(x) else np.nan
    r = {'Needless alerts per shift': rate(n2, nev),
         'Needless alerts per shift, clearly safe': rate(n2, safe),
         'Break soon or Stop per shift, near misses': rate(n2, near),
         'Stop work per shift, near misses': rate(n3, near),
         'Warned 15+ min': mean(lead2[ev] >= 15),
         'Warned 15 to 45 min': mean((lead2[ev] >= 15) & (lead2[ev] <= 45)),
         'Median warning (min)': med(lead2[ev][lead2[ev] > 0]),
         'Stop work: median min before event': med(lead3[ev][f3[ev]]),
         'Stop work within 10 min of event': mean(f3[ev] & (lead3[ev] <= 10)),
         'Event sessions with no Stop work first': int((~f3[ev]).sum()),
         'False alarms per session (bench count)': mean(any2_b[nev]),
         'False alarms per session (whole session)': mean(any2[nev]),
         'Near misses with Break soon or Stop': mean(any2[near]),
         'Clearly safe with Break soon or Stop': mean(any2[safe]),
         'Time on alert, sessions without event': t2[nev].sum() / I.minutes[nev].sum() if nev.any() else np.nan,
         'Buzzes per hour, sessions without event': nup[nev].sum() / hrs[nev].sum() if nev.any() else np.nan,
         'Buzzes per hour, event sessions': nup[ev].sum() / hrs[ev].sum() if ev.any() else np.nan,
         'Event sessions': int(ev.sum()), 'Sessions without event': int(nev.sum()),
         'Hours without event': float(hrs[nev].sum())}
    for N in buddy:                          # Buddy check = Stop work still on after N minutes (before the hold)
        rl = run_length(I, tier >= 3)
        bl, bf = _first_lead(I, rl >= N, I.mev)
        b_on = (rl == N)
        r[f'Buddy check {N} min: event sessions, before the event'] = mean(bf[ev])
        r[f'Buddy check {N} min: median min before event'] = med(bl[ev][bf[ev]])
        r[f'Buddy check {N} min: per shift, sessions without event'] = rate(cnt(b_on), nev)
        r[f'Buddy check {N} min: near misses with one'] = mean(bf[near])
        r[f'Buddy check {N} min: clearly safe with one'] = mean(bf[safe])
    return r


def cut_chances(cuts):
    """Median tier cutoffs over folds (on the calibrated, smoothed score these read as chances of an event in 30 min)."""
    return {k: float(np.median([c[k] for c in cuts])) for k in TIERS[1:]}


# Check against the scores Netsu_07 saved
def netsu07_check(I, sc_test_model, split_name, model, folder):
    """Compare our held-out scores on bench minutes with the scores Netsu_07 cached for the same model and split.
    Returns (max absolute difference, Netsu_07 metrics) or None if the cache file is not there."""
    fn = os.path.join(folder, f'{model}_new_bench_{split_name.replace(" ", "_")}.pkl')
    if not os.path.exists(fn):
        return None
    old = pickle.load(open(fn, 'rb'))
    ours = np.full(len(I.tc), np.nan)
    for f in sc_test_model:
        ours[f['te']] = f['test'][f['te']]
    a, b = ours[I.bench], np.asarray(old['oof'])
    if len(a) != len(b):
        return np.inf, old['metrics']
    return float(np.nanmax(np.abs(a - b))), old['metrics']
