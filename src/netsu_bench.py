"""netsu_bench.py: the final test setup that we use from Netsu_07 on.

It reuses the loading code and the 23 inputs from netsu_core.py and adds the changes we made after
re-reading the PROSPIE key sheet. The new label also counts a session as an event when it was stopped
because the person could not go on. The main input set drops the 6 schedule inputs, which leaves 17.
There is also a first-bout window that only uses the minutes before rest 2.

We test by person (the main 5-fold split plus reshuffles) and across the two groups of people. The file
also has our monotone gradient boosting model (GBm) and the outside test on the public cycling dataset.
Every cutoff is set on training people only, and core temperature is only used to make the label.
"""
import os, pickle, re, time, warnings, hashlib, urllib.request
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, netsu_core as nc
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

S = nc.SEED
ITERS = int(os.environ.get('NETSU_ITERS', 300))   # trees in gradient boosting (300 = the real run)

SCHEDULE = ['work', 'work_cum', 'work_30', 'mins_in_state', 'elapsed', 'heat_cum']
INPUT_SETS = {
    'All 23 (old)':          nc.FULL,
    'No schedule (17)':      [f for f in nc.FULL if f not in SCHEDULE],
    'Environment only (3)':  ['env_t_f', 'env_rh_f', 'solar_on'],                              # H1 control
    'Right now only (5)':    ['hr_f', 'sk_lowerarm_f', 'env_t_f', 'env_rh_f', 'solar_on'],    # H2 control
    # cycling test only (step 10): no personal-baseline inputs, because the cycling sessions start without rest
    'Heart rate + air (9)':  ['hr_f', 'hr_m10', 'hr_m30', 'hr_m60', 'hr_slope10', 'hr_slope30', 'env_t_f', 'env_rh_f', 'solar_on'],
    'Heart rate + chest skin + air (15)': ['hr_f', 'hr_m10', 'hr_m30', 'hr_m60', 'hr_slope10', 'hr_slope30', 'sk_lowerarm_f',
                                           'wr_m10', 'wr_m30', 'wr_m60', 'wr_slope10', 'wr_slope30', 'env_t_f', 'env_rh_f', 'solar_on'],
}
# Monotone version: risk may only rise with these inputs (levels of heart rate, skin temperature, air temperature,
# humidity, sun). Trends (slopes) stay free.
MONO_UP = {'hr_f', 'hr_dbase', 'hr_m10', 'hr_m30', 'hr_m60', 'sk_lowerarm_f', 'wr_dbase', 'wr_m10', 'wr_m30', 'wr_m60',
           'env_t_f', 'env_rh_f', 'solar_on'}
STOP_EVENTS = (2, 3)
KINDS = ['Reached 38.5', 'Stopped (could not go on)', 'Near miss', 'Clearly safe']


# Labels and table
def add_labels(df, label='new', window='session', horizon=30, thresh=nc.THRESH):
    """y = 1 if the event happens within `horizon` min, 0 if not, NaN if unknowable. Columns keep netsu_core names
    (crosses = session has an event, mins_to_cross = minutes to the event) so the bench maths is unchanged."""
    out = []
    for _, g in df.groupby('trial', sort=False):
        g = g.copy()
        if window == 'first_bout':
            r2 = np.flatnonzero(g.event.values == 7)
            if len(r2): g = g.iloc[:r2[0]].copy()
        core, t, ev = g.core.values, g.tmin.values, g.event.values
        ic = np.flatnonzero(core >= thresh); t_core = t[ic[0]] if len(ic) else np.nan
        istop = np.flatnonzero(np.isin(ev, STOP_EVENTS)) if label == 'new' else []
        t_stop = t[istop[0]] if len(istop) else np.nan
        t_ev = np.nanmin([t_core, t_stop]) if (len(ic) or len(istop)) else np.nan
        y = np.full(len(g), np.nan)
        for i in range(len(g)):
            if not np.isnan(t_ev):
                if t[i] < t_ev: y[i] = 1.0 if t_ev - t[i] <= horizon else 0.0
            elif t[i] + horizon <= t[-1]:
                y[i] = 0.0
        peak = np.nanmax(core) if np.isfinite(core).any() else np.nan
        kind = (KINDS[0] if (not np.isnan(t_core) and (np.isnan(t_stop) or t_core <= t_stop)) else KINDS[1]) if not np.isnan(t_ev) \
            else (KINDS[2] if peak >= 38.0 else KINDS[3])
        g['y'], g['crosses'], g['mins_to_cross'], g['trial_peak'], g['kind'] = y, not np.isnan(t_ev), t_ev - t, peak, kind
        g['cohort'] = 'A (conditions 1-3)' if g.cond.iloc[0] <= 3 else 'B (conditions 6-11)'
        out.append(g)
    return pd.concat(out)


def make_table(df, label='new', window='session'):
    lab = add_labels(df, label, window)
    f = pd.concat([nc.build_inputs(g) for _, g in lab.groupby('trial', sort=False)])
    t = f[(f.tmin >= 10) & f.y.notna()].sort_values(['trial', 'tmin']).reset_index(drop=True)
    t['tc'] = pd.factorize(t.trial)[0]
    return t


def session_table(t):
    return t.groupby('trial', sort=False).agg(pid=('pid', 'first'), kind=('kind', 'first'), cohort=('cohort', 'first'))


# Models and splits
def make_model(kind, feats=None):
    if kind == 'GB':
        return HistGradientBoostingClassifier(max_depth=5, learning_rate=0.1, max_iter=ITERS, class_weight='balanced', random_state=S)
    if kind == 'GBm':                                  # same settings, plus monotone constraints (names must be inputs in use)
        return HistGradientBoostingClassifier(max_depth=5, learning_rate=0.1, max_iter=ITERS, class_weight='balanced', random_state=S,
                                              monotonic_cst={f: 1 for f in feats if f in MONO_UP})
    if kind == 'B4':
        return nc.logreg()
    raise ValueError(kind)


def person_splits(old_bench, n_reshuffle):
    """Lists of (train people, test people). Main split = the exact folds of the old bench (netsu_core.evaluate);
    reshuffles = same person shuffles as Netsu_04 and 06. Reused for every table so people stay in the same folds."""
    out = {'main': [(np.unique(old_bench.pid.values[tr]), np.unique(old_bench.pid.values[te]))
                    for tr, te in GroupKFold(5).split(old_bench, old_bench.y, old_bench.pid)]}
    ppl = np.unique(old_bench.pid)
    for s in range(1, n_reshuffle + 1):
        p = np.random.default_rng(s).permutation(ppl)
        out[f'reshuffle {s}'] = [(np.setdiff1d(ppl, p[f::5]), np.sort(p[f::5])) for f in range(5)]
    return out


def cohort_splits(t):
    a = np.unique(t.pid[t.cohort.str.startswith('A')]); b = np.unique(t.pid[t.cohort.str.startswith('B')])
    return {'A to B': [(a, b)], 'B to A': [(b, a)]}


# Fast bench maths (same answers as netsu_core.choose_cutoff / first_alerts)
def _starts(t):
    return np.r_[0, np.flatnonzero(np.diff(t.tc.values)) + 1]


def choose_cutoff(t, s, rows, share=0.80, lead=15):
    """Highest cutoff that still warns `share` of event sessions at least `lead` min early, using `rows` only."""
    st = _starts(t); tc = t.tc.values
    v = np.where(rows & (t.mins_to_cross.values >= lead), s, -np.inf)
    M = np.maximum.reduceat(v, st)
    sess = np.zeros(len(st), bool); sess[np.unique(tc[rows])] = True
    M = M[sess & t.crosses.values[st].astype(bool)]
    thr = np.quantile(s[rows], np.linspace(0.995, 0.05, 120))
    ok = (M[:, None] >= thr[None, :]).mean(0) >= share
    return thr[np.argmax(ok)] if ok.any() else np.quantile(s[rows], 0.05)


def first_alerts(t, s, thr, rows):
    st = _starts(t); tc = t.tc.values
    sess = np.unique(tc[rows]); hit = np.flatnonzero(rows & (s >= thr))
    ts, first = np.unique(tc[hit], return_index=True); fi = hit[first]
    d = pd.DataFrame({'tc': sess, 'trial': t.trial.values[st][sess], 'pid': t.pid.values[st][sess],
                      'crosses': t.crosses.values[st][sess].astype(bool), 'kind': t.kind.values[st][sess],
                      'peak': t.trial_peak.values[st][sess]}).set_index('tc')
    d['fired'] = False; d.loc[ts, 'fired'] = True
    d['lead'] = 0.0; d.loc[ts, 'lead'] = t.mins_to_cross.values[fi]; d.loc[~d.crosses, 'lead'] = 0.0
    return d.reset_index()


def summarise(a):
    c, x = a[a.crosses], a[~a.crosses]
    lead_ok = c.lead[c.lead > 0]
    stp = c[c.kind == KINDS[1]]
    return {'Warned 15+ min': (c.lead >= 15).mean(),
            'Median warning (min)': float(np.median(lead_ok)) if len(lead_ok) else np.nan,
            'False alarms': x.fired.mean(),
            'Near misses alerted': x[x.kind == KINDS[2]].fired.mean(),
            'Clearly safe alerted': x[x.kind == KINDS[3]].fired.mean() if (x.kind == KINDS[3]).any() else np.nan,
            'Stopped sessions warned 15+ min': (stp.lead >= 15).mean() if len(stp) else np.nan,
            'Event sessions': len(c), 'Sessions without event': len(x)}


# One evaluation
def evaluate(t, feats, model, folds):
    """Honest test: for each fold, the cutoff comes from an inner 4-fold split of the training people.
    Returns metrics for the tested people, the scores, and per-session alerts (for the bootstrap)."""
    pid, y = t.pid.values, t.y.values
    oof = np.full(len(t), np.nan); al = []; on = np.zeros(len(t), bool)
    for tr_p, te_p in folds:
        tr, te = np.isin(pid, tr_p), np.isin(pid, te_p)
        trI = np.flatnonzero(tr); inner = np.full(len(t), np.nan)
        for a, b in GroupKFold(4).split(trI, y[trI], pid[trI]):
            m = make_model(model, feats).fit(t.iloc[trI[a]][feats], y[trI[a]])
            inner[trI[b]] = nc._score(m, t.iloc[trI[b]][feats])
        thr = choose_cutoff(t, np.nan_to_num(inner, nan=-np.inf), tr)
        m = make_model(model, feats).fit(t.loc[tr, feats], y[tr])
        oof[te] = nc._score(m, t.loc[te, feats])
        on[te] = oof[te] >= thr
        al.append(first_alerts(t, np.nan_to_num(oof, nan=-np.inf), thr, te))
    tested = ~np.isnan(oof)
    a = pd.concat(al, ignore_index=True)
    r = {'AUROC': roc_auc_score(y[tested], oof[tested]), **summarise(a),
         'Time on alert, sessions without event': on[tested & ~t.crosses.values.astype(bool)].mean()}
    am = first_alerts(t, np.nan_to_num(oof, nan=-np.inf), choose_cutoff(t, np.nan_to_num(oof, nan=-np.inf), tested), tested)
    r['False alarms (matched 80%)'] = am[~am.crosses].fired.mean()
    return dict(metrics=r, oof=oof, alerts=a, matched=am)


def boot_vs(a, base, n=2000):
    """95% person-bootstrap range of the change in false alarms (a minus base), same sessions."""
    a = a.set_index('trial').loc[base.trial]; ok = ~base.crosses.values
    d = (a.fired.values.astype(int) - base.fired.values.astype(int))[ok]; pid = base.pid.values[ok]
    ppl = np.unique(base.pid); rng = np.random.default_rng(S); idx = {p: np.flatnonzero(pid == p) for p in ppl}; out = []
    for _ in range(n):
        k = np.concatenate([idx[p] for p in rng.choice(ppl, len(ppl))])
        if len(k): out.append(d[k].mean())
    lo, hi = np.percentile(out, [2.5, 97.5]); return f'{lo*100:+.0f} to {hi*100:+.0f} pts'


def cached(path, fn):
    if path and os.path.exists(path): return pickle.load(open(path, 'rb'))
    r = fn()
    if path: pickle.dump(r, open(path, 'wb'))
    return r


def run(tables, plan, splits, out_dir=None, log=print):
    """plan = list of (row name, table key, input set, model, split names). Each (row, split) is cached."""
    res = {}
    for row, tkey, iset, model, snames in plan:
        t0 = time.time()
        for sn in snames:
            key = f'{row} @ {sn}'
            path = f"{out_dir}/{re.sub(r'[^A-Za-z0-9]+', '_', key).strip('_')}.pkl" if out_dir else None
            res[key] = cached(path, lambda: evaluate(tables[tkey], INPUT_SETS[iset], model, splits[sn]))
        log(f'{row}: done ({(time.time() - t0) / 60:.1f} min)')
    return res


# Outside data: the cycling dataset (step 10)
CYCLING_URL = 'https://ndownloader.figshare.com/files/54711737'
CYCLING_MD5 = '01214bfc835215fe1a5d3f5da1e9ad52'
CYCLING_HR_MINUTES = 'minutes 6-10, 21-25, 36-40 and 51-56'


def load_cycling(fn='cycling_core_validity.xlsx'):
    """McLaughlin, Aguilera & D'Lugos 2025, J Therm Biol 104241 (figshare 29120024, CC BY 4.0): 24 people, 60 min of
    constant-load cycling at about 36 C and 21% rh, rectal temperature every minute. Returned in the PROSPIE layout
    (one row per minute) so netsu_core.build_inputs works unchanged:
      core = rectal temperature (the answer key); core_sensor = the CORE chest sensor's core estimate
      sk_lowerarm = the skin probe beside the CORE sensor (chest side; the dataset has no wrist or forearm skin)
      hr = heart rate, measured only in CYCLING_HR_MINUTES (3 typing errors above 1000 bpm become missing)
      env_t, env_rh = 8 spot readings per session, carried across the session; no sun (solar = 1, lamp off); workrest = 1
    """
    if not os.path.exists(fn):
        urllib.request.urlretrieve(CYCLING_URL, fn)
    assert hashlib.md5(open(fn, 'rb').read()).hexdigest() == CYCLING_MD5, 'Cycling file does not match figshare'
    x = pd.read_excel(fn, sheet_name=None, header=None)

    def block(sheet, name):
        s = x[sheet]; hdr = [str(v).strip() if isinstance(v, str) else '' for v in s.iloc[0]]
        c0 = next(i for i, v in enumerate(hdr) if v.startswith(name)); ids = []
        while c0 + len(ids) < s.shape[1] and pd.notna(s.iloc[1, c0 + len(ids)]):
            ids.append(int(float(s.iloc[1, c0 + len(ids)])))
        return ids, s.iloc[2:, c0:c0 + len(ids)].apply(pd.to_numeric, errors='coerce').to_numpy(float, copy=True)

    ids, rect = block('Core Temp', 'Rectal'); ids2, core_s = block('Core Temp', 'CORE')
    ids3, skin = block('Skin Temp', 'YSI'); ids4, skin_s = block('Skin Temp', 'CORE')
    ids5, hr = block('Exercise Data', 'HR'); ids6, ta = block('Environmental Conditions', 'Ambient Temp'); ids7, rh = block('Environmental Conditions', 'Ambient RH')
    assert ids == ids2 == ids3 == ids4 == ids5 == ids6 == ids7 and len(ids) == 24 and rect.shape[0] == 60
    hr[(hr < 30) | (hr > 220)] = np.nan
    env_min = [int(str(v).split('-')[-1]) for v in x['Environmental Conditions'].iloc[2:2 + ta.shape[0], 1]]
    demo = x['Demographics'].iloc[1:].set_index(0)
    rows = []
    for j, sid in enumerate(ids):
        g = pd.DataFrame({'tmin': np.arange(1, 61, dtype=float), 'core': rect[:, j], 'core_sensor': core_s[:, j],
                          'sk_lowerarm': skin[:, j], 'sk_core_sensor': skin_s[:, j], 'hr': hr[:, j]})
        g['env_t'] = pd.Series(ta[:, j], index=np.array(env_min) - 1).reindex(range(60)).ffill().bfill().values
        g['env_rh'] = pd.Series(rh[:, j], index=np.array(env_min) - 1).reindex(range(60)).ffill().bfill().values
        g['pid'] = 1000 + sid; g['trial'] = f'cyc_{sid}'; g['cond'] = 0; g['event'] = np.nan
        g['workrest'] = 1; g['solar'] = 1; g['clothing'] = np.nan
        g['sex'] = demo.loc[sid, 1] if sid in demo.index else np.nan
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def core_sensor_check(dc, line=38.5):
    """How close the CORE chest sensor's core estimate is to rectal temperature (no model involved)."""
    d = dc.dropna(subset=['core', 'core_sensor']); diff = d.core_sensor - d.core; hot = d.core >= 38.0
    cross = []
    for _, g in dc.groupby('trial'):
        tr = g.tmin.values[g.core.values >= line]; ts = g.tmin.values[g.core_sensor.values >= line]
        cross.append((tr[0] if len(tr) else np.nan, ts[0] if len(ts) else np.nan))
    cross = np.array(cross); both = ~np.isnan(cross).any(1); gap = cross[both, 1] - cross[both, 0]
    return pd.DataFrame([
        ['Minutes compared', f'{len(d)} ({d.trial.nunique()} people)'],
        ['Sensor minus rectal, mean (SD)', f'{diff.mean():+.2f} C ({diff.std():.2f})'],
        ['Within 0.3 C of rectal', f'{(diff.abs() <= 0.3).mean():.0%} of minutes'],
        ['Sensor minus rectal when rectal is 38.0 C or more, mean (SD)', f'{diff[hot].mean():+.2f} C ({diff[hot].std():.2f}), {int(hot.sum())} minutes'],
        [f'Reached {line} C by rectal', f'{int((~np.isnan(cross[:, 0])).sum())} of {len(cross)} people'],
        [f'Reached {line} C by the sensor', f'{int((~np.isnan(cross[:, 1])).sum())} of {len(cross)} people'],
        [f'Rectal reached {line} C, sensor never did', f'{int((~np.isnan(cross[:, 0]) & np.isnan(cross[:, 1])).sum())}'],
        [f'Sensor reached {line} C, rectal never did', f'{int((np.isnan(cross[:, 0]) & ~np.isnan(cross[:, 1])).sum())}'],
        ['When both crossed: sensor minus rectal crossing time, median (range)',
         f'{np.median(gap):+.0f} min ({gap.min():+.0f} to {gap.max():+.0f})' if both.any() else 'n/a'],
    ], columns=['Check', 'Value'])


def external_test(train, test, feats, model, rows=None):
    """Train on every PROSPIE person, set the alert cutoff on PROSPIE only (inner 5-fold split of people, same 80% /
    15-min rule as the bench), then score the outside data with no retraining and no tuning on it.
    rows: which outside minutes to score (default all). Also reports a matched 80% cutoff set on the outside data
    (not something a band could do; only for comparing models)."""
    pid, y = train.pid.values, train.y.values
    inner = np.full(len(train), np.nan)
    for a, b in GroupKFold(5).split(train, y, pid):
        m = make_model(model, feats).fit(train.iloc[a][feats], y[a]); inner[b] = nc._score(m, train.iloc[b][feats])
    thr = choose_cutoff(train, inner, np.ones(len(train), bool))
    m = make_model(model, feats).fit(train[feats], y)
    rows = np.ones(len(test), bool) if rows is None else np.asarray(rows, bool)
    s = np.full(len(test), -np.inf); s[rows] = nc._score(m, test.loc[rows, feats])
    a = first_alerts(test, s, thr, rows)
    am = first_alerts(test, s, choose_cutoff(test, s, rows), rows)
    yt = test.y.values[rows]
    x = a[~a.crosses]
    tt = test[rows].assign(_s=s[rows])
    within = [roc_auc_score(g.y, g._s) for _, g in tt.groupby('trial') if g.y.nunique() > 1]
    r = {'AUROC': roc_auc_score(yt, s[rows]) if len(np.unique(yt)) > 1 else np.nan,
         'AUROC within each person': float(np.mean(within)) if within else np.nan, 'People with both answers': len(within), **summarise(a),
         'False alarms (matched 80%)': am[~am.crosses].fired.mean(),
         'Sessions without event alerted': f'{int(x.fired.sum())} of {len(x)}'}
    return dict(metrics=r, scores=s, alerts=a, matched=am, cutoff=thr)
