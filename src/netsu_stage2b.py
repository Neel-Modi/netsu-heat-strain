"""netsu_stage2b.py: shared code for Netsu_14 and Netsu_15 (our second round of tests).

For Netsu_14 it has the band choices. These are the Stop work source, the Buddy check length and
hysteresis, each picked on the training people of a fold. For Netsu_15 it has the dropout training
and the personal adapter. Both notebooks use perturb() and same() for their leak test.

Nothing in this file reads a held-out person's answers to make a choice.
"""
import warnings
warnings.filterwarnings('ignore')
from types import SimpleNamespace
import numpy as np, pandas as pd
import netsu_core as nc, netsu_bench as nb, netsu_alerts_v2 as va, netsu_tte as tt
from sklearn.model_selection import GroupKFold

S = nc.SEED
FEATS = va.FEATS                                   # the 17 inputs

# Settings fixed before the run (Dec 1)
STOP_HS = (5, 10, 15)                              # E1 (b) 10-min, (c) 5-min, (d) 15-min answer of M1
M1_INNER_H = (5, 10, 15, tt.BREAK_H)               # M1 answers needed on inner training people
CANDS = ('a', 'b', 'c', 'd', 'e')
CAND_H = {'b': 10, 'c': 5, 'd': 15}
CAND_NAME = {'a': '(a) GBm one score (design A)', 'b': '(b) M1, Stop work on the 10-min answer',
             'c': '(c) M1, Stop work on the 5-min answer', 'd': '(d) M1, Stop work on the 15-min answer',
             'e': '(e) Break soon from GBm, Stop work from M1 (best of b to d)'}
ORDER_MAX = 0.05                                   # E1 step 1: Stop work before Break soon in at most 5% of event sessions
TIE_RATE = 0.02                                    # E1 step 3: within 0.02 switch-ons per hour -> shorter median lead
BUDDY_NS = tuple(range(1, 11))                     # E2: Buddy check = Stop work on for N minutes in a row, N 1 to 10
BUDDY_COVER = 0.75                                 # E2: Buddy check 1+ min before the event in at least 75% of event sessions
BUDDY_DEFAULT = 2                                  # E2: if no N passes, keep N = 2 (Netsu_08)
HYST_G = (0.02, 0.05, 0.10)                        # hysteresis gap grid (on the calibrated, smoothed score)
HYST_WARN = 0.80                                   # hysteresis: inner warned 15+ min at least 80%
HOLD = 10                                          # the 10-minute hold
HOLD_SWEEP = (0, 5, 10, 15, 20, 25, 30)            # E3, reported only
TARGET_SWEEP = tuple(round(x, 2) for x in np.arange(0.50, 0.951, 0.05))   # E3 Break soon target 50 to 95%, reported only


# Netsu_14: M1 parts for several Stop work horizons
def m1_fold_parts(I, Y, sc_m1, fam=va.PICKED, stop_hs=STOP_HS):
    """netsu_tte.fold_logic_m1 with Stop work read from each horizon in stop_hs. Per fold: isotonic calibration per
    horizon on training people's inner scores; the alert setting picked on the 30-min answer (fewest false alarms on
    training people at the Break soon rule); the same setting for every Stop work horizon; each Stop work cutoff set
    on training people so 80% of event sessions get Stop work 5+ min ahead."""
    out = []
    for f in sc_m1:
        cal_in, cal_te = {}, {}
        for h in sorted(set(stop_hs) | {tt.BREAK_H}):
            iso = va.calibrator(np.where(f['tr'], f['inner'][h], np.nan), Y[h])
            cal_in[h], cal_te[h] = va.calibrate(iso, f['inner'][h]), va.calibrate(iso, f['test'][h])
        best = None
        for cfg in va.LOGIC[fam]:
            s_in = va.transform(I, fam, cfg, f['inner'][tt.BREAK_H], cal_in[tt.BREAK_H])
            c = va.cutoff(I, s_in, f['tr'], **va.TIER_RULE['Break soon'])
            fa = va.first_alerts(I, s_in, c, f['tr']).pipe(lambda a: a[~a.crosses].fired.mean())
            if best is None or fa < best[0] - 1e-12:
                best = (fa, cfg, c, s_in)
        _, cfg, c, s30_in = best
        s30_te = va.transform(I, fam, cfg, f['test'][tt.BREAK_H], cal_te[tt.BREAK_H])
        stop = {}
        for h in stop_hs:
            si = va.transform(I, fam, cfg, f['inner'][h], cal_in[h])
            st = va.transform(I, fam, cfg, f['test'][h], cal_te[h])
            stop[h] = dict(s_in=si, s_te=st, cut=va.cutoff(I, si, f['tr'], **va.TIER_RULE['Stop work']))
        out.append(dict(tr=f['tr'], te=f['te'], cfg=cfg, cut_break=c, s_in=s30_in, s_te=s30_te, stop=stop,
                        cut_att=va.cutoff(I, s30_in, f['tr'], **va.TIER_RULE['Attention'])))
    return out


# Netsu_14: candidates and tiers
def candidate(kind, gp, mp, h=None):
    """One Stop work source for one fold, as scores and cutoffs.
    kind 'A'  : GBm design A (gp = netsu_alerts_v2.fold_logic part): one score, Stop work cutoff never below Break soon.
    kind 'M1' : Attention and Break soon from M1's 30-min answer, Stop work from M1's h-min answer (as netsu_tte.band_m1).
    kind 'MIX': Attention and Break soon from GBm, Stop work from M1's h-min answer (cutoff as M1's own)."""
    if kind == 'A':
        return dict(kind=kind, h=None, brk_in=gp['s_in'], brk_te=gp['s_te'], stop_in=gp['s_in'], stop_te=gp['s_te'],
                    cut_att=gp['cut_att'], cut_brk=gp['cut_break'], cut_stop=gp['cut_stop'], floor=True)
    src = gp if kind == 'MIX' else mp
    st = mp['stop'][h]
    return dict(kind=kind, h=h, brk_in=src['s_in'], brk_te=src['s_te'], stop_in=st['s_in'], stop_te=st['s_te'],
                cut_att=src['cut_att'], cut_brk=src['cut_break'], cut_stop=st['cut'], floor=False)


def eff_cuts(c, brk=None):
    """Cutoffs as the band uses them. brk: a Break soon cutoff other than the planned one (E3 curve only)."""
    b = c['cut_brk'] if brk is None else brk
    return dict(att=min(c['cut_att'], b), brk=b, stop=max(c['cut_stop'], b) if c['floor'] else c['cut_stop'])


def tier_of(I, c, rows, side, brk=None):
    """Tier per minute (0 to 3, before the hold) on `rows` (training people: side 'in'; test people: side 'te')."""
    e = eff_cuts(c, brk)
    b = np.nan_to_num(c['brk_' + side], nan=-np.inf); s = np.nan_to_num(c['stop_' + side], nan=-np.inf)
    t = np.where(b >= e['att'], 1, 0)
    t = np.where(b >= e['brk'], 2, t)
    t = np.where(s >= e['stop'], 3, t)
    return np.where(rows, t, 0)


def sessions_of(I, rows):
    sel = np.zeros(I.n, bool); sel[np.unique(I.tc[rows])] = True
    return sel


def _first_idx(I, mask):
    """Per session: row number of the first minute where mask is true (-1 if never)."""
    idx = np.flatnonzero(mask)
    ts, first = np.unique(I.tc[idx], return_index=True)
    out = np.full(I.n, -1); out[ts] = idx[first]
    return out


def stop_stats(I, tier, sel, h=HOLD):
    """netsu_tte.stop_detail over the sessions in sel: Stop work switch-ons (after the hold) per hour of sessions
    without an event, first Stop work lead in event sessions."""
    held = va.hold(I, tier, h); on3 = held >= 3
    on = on3 & (va._prev(I, on3.astype(int)) == 0)
    n3 = np.bincount(I.tc, weights=on.astype(float), minlength=I.n)
    lead3, f3 = va._first_lead(I, tier >= 3, I.mev)
    ev, nev = sel & I.crosses, sel & ~I.crosses
    hrs = I.minutes / 60
    return dict(onsets=n3, per_hour=float(n3[nev].sum() / hrs[nev].sum()),
                median_lead=float(np.median(lead3[ev & f3])) if (ev & f3).any() else np.nan,
                five_plus=float(np.mean(f3[ev] & (lead3[ev] >= 5))), within10=float(np.mean(f3[ev] & (lead3[ev] <= 10))),
                lead=lead3, fired=f3)


def order_share(I, c, rows, side, sel):
    """E1 step 1: share of event sessions in sel whose first Stop work minute comes strictly before their first Break
    soon minute (or with no Break soon at all). Read on the scores against their cutoffs, before the hold."""
    e = eff_cuts(c)
    b = np.nan_to_num(c['brk_' + side], nan=-np.inf); s = np.nan_to_num(c['stop_' + side], nan=-np.inf)
    fb, fs = _first_idx(I, rows & (b >= e['brk'])), _first_idx(I, rows & (s >= e['stop']))
    ev = sel & I.crosses
    bad = (fs >= 0) & ((fb < 0) | (fs < fb))
    return float(bad[ev].mean())


def e1_stats(I, c, rows, side, sel):
    t = tier_of(I, c, rows, side)
    st = stop_stats(I, t, sel)
    return dict(order=order_share(I, c, rows, side, sel), per_hour=st['per_hour'], median_lead=st['median_lead'],
                five_plus=st['five_plus'])   # five_plus is reported (the cutoff aims at 80%); it is not part of the rule


def pick_source(stats, names):
    """E1 rule on inner training people: (1) drop a source whose Stop work comes before Break soon in more than 5% of
    event sessions; (2) lowest Stop work switch-ons per hour of sessions without an event; (3) among sources within
    0.02 per hour of the lowest, the shorter median lead. Further ties: lower switch-ons, then list order (our
    tie-break, added before the run). Returns (pick, note); pick is None (with a note) if every source failed step 1."""
    ok = [n for n in names if stats[n]['order'] <= ORDER_MAX]
    if not ok:
        return None, 'every source failed the tier-order step'
    note = ''
    low = min(stats[n]['per_hour'] for n in ok)
    near = [n for n in ok if stats[n]['per_hour'] <= low + TIE_RATE + 1e-12]
    lead = lambda n: stats[n]['median_lead'] if np.isfinite(stats[n]['median_lead']) else np.inf
    pick = sorted(near, key=lambda n: (lead(n), stats[n]['per_hour'], list(names).index(n)))[0]
    return pick, note


def buddy_stats(I, tier, sel, ns=BUDDY_NS):
    """E2 numbers per N over the sessions in sel (tier before the hold, as netsu_alerts_v2.band_metrics)."""
    rl = va.run_length(I, tier >= 3)
    l3, f3 = va._first_lead(I, tier >= 3, I.mev)
    ev, nev = sel & I.crosses, sel & ~I.crosses
    hrs = I.minutes / 60
    med = lambda x: float(np.median(x)) if len(x) else np.nan
    stop_med, stop_share = med(l3[ev & f3]), float(f3[nev].mean())
    out = {}
    for N in ns:
        bl, bf = va._first_lead(I, rl >= N, I.mev)
        n_on = np.bincount(I.tc, weights=(rl == N).astype(float), minlength=I.n)
        out[N] = dict(median_lead=med(bl[ev & bf]), stop_median_lead=stop_med, share_noevent=float(bf[nev].mean()),
                      stop_share_noevent=stop_share, cover=float(np.mean(bf[ev] & (bl[ev] >= 1))),
                      per_hour=float(n_on[nev].sum() / hrs[nev].sum()), per_shift=float(va.SHIFT_H * n_on[nev].sum() / hrs[nev].sum()),
                      onsets=n_on)
    return out


def buddy_passes(b):
    sev = (b['median_lead'] < b['stop_median_lead']) and (b['share_noevent'] < b['stop_share_noevent'])
    return bool(sev), bool(b['cover'] >= BUDDY_COVER)


def pick_buddy(bs):
    """E2 rule: among N passing the severity order (shorter median lead than Stop work AND a lower share of sessions
    without an event, both strict) and the 75% coverage, the fewest Buddy checks per hour of sessions without an
    event; ties go to the smaller N. If no N passes, N = 2 (Netsu_08). Returns (N, note)."""
    ok = [N for N in sorted(bs) if all(buddy_passes(bs[N]))]
    if not ok:
        return BUDDY_DEFAULT, 'no N passed; kept N = 2'
    return sorted(ok, key=lambda N: (bs[N]['per_hour'], N))[0], ''


# Netsu_14: hysteresis
def hyst_on(I, s, cut, g):
    """On from the first minute the score reaches the cutoff; stays on until it falls below cutoff minus g; off at the
    start of every session. Current and past minutes only."""
    s = np.nan_to_num(np.asarray(s, float), nan=-np.inf)
    start = np.zeros(len(s), bool); start[I.starts] = True
    out = np.zeros(len(s), bool); state = False; lo = cut - g
    for i, (v, st) in enumerate(zip(s.tolist(), start.tolist())):
        if st:
            state = False
        state = (v >= lo) if state else (v >= cut)
        out[i] = state
    return out


def hyst_tier(I, gp, rows, side, g):
    """Hysteresis tier on GBm design A: Attention as design A; Break soon and Stop work with the hysteresis gap g."""
    c = candidate('A', gp, None)
    e = eff_cuts(c)
    s = np.nan_to_num(c['brk_' + side], nan=-np.inf)
    t = np.where(s >= e['att'], 1, 0)
    t = np.where(hyst_on(I, s, e['brk'], g), 2, t)
    t = np.where(hyst_on(I, s, e['stop'], g), 3, t)
    return np.where(rows, t, 0)


def needless_onsets(I, tier, h=HOLD):
    """Break soon or Stop work switching on (from a lower tier, after the hold), per session (= band_metrics' count)."""
    held = va.hold(I, tier, h); on2 = held >= 2
    on = on2 & (va._prev(I, on2.astype(int)) == 0)
    return np.bincount(I.tc, weights=on.astype(float), minlength=I.n)


def hyst_stats(I, gp, rows, sel, g):
    t = hyst_tier(I, gp, rows, 'in', g)
    n2 = needless_onsets(I, t)
    lead2, _ = va._first_lead(I, t >= 2, I.mev)
    ev, nev = sel & I.crosses, sel & ~I.crosses
    hrs = I.minutes / 60
    return dict(per_hour=float(n2[nev].sum() / hrs[nev].sum()), warned=float(np.mean(lead2[ev] >= 15)))


def pick_gap(hs):
    """Hysteresis rule: fewest inner needless switch-ons per hour among gaps with inner warned 15+ min at least 80%; ties go
    to the smaller gap (our tie-break). If no gap reaches 80% (the gap cannot change when an alert first comes on,
    so all pass or all fail), the fewest switch-ons is taken so the band can still be reported, the fold is flagged, and
    the notebook's hysteresis verdict cannot be PASS (the planned eligibility was not met)."""
    ok = [g for g in sorted(hs) if hs[g]['warned'] >= HYST_WARN]
    note = '' if ok else 'no gap reached 80% inner warned; fewest switch-ons taken'
    pool = ok if ok else sorted(hs)
    return sorted(pool, key=lambda g: (hs[g]['per_hour'], g))[0], note


# Netsu_14: every training-people choice of one fold
def fold_choices(I, gp, mp):
    """E1 source, E2 Buddy minutes and hysteresis gap for one outer fold, chosen on inner training people only.
    gp: netsu_alerts_v2.fold_logic part (GBm); mp: m1_fold_parts part (M1)."""
    rows = gp['tr']; sel = sessions_of(I, rows)
    C = {'a': candidate('A', gp, mp)}
    for k, h in CAND_H.items():
        C[k] = candidate('M1', gp, mp, h)
    st = {k: e1_stats(I, C[k], rows, 'in', sel) for k in ('a', 'b', 'c', 'd')}
    best_m1, note_bd = pick_source(st, ('b', 'c', 'd'))
    if best_m1 is None:            # no M1 source passed step 1, so there is no "best of b to d": (e) is not built in this fold
        names = ('a', 'b', 'c', 'd')
        C['e'] = None
        note_bd = 'no M1 source passed the tier-order step, so (e) was not built'
    else:
        C['e'] = candidate('MIX', gp, mp, CAND_H[best_m1])
        st['e'] = e1_stats(I, C['e'], rows, 'in', sel)
        names = CANDS
    pick, note = pick_source(st, names)    # (a) never fails step 1 (Stop work cutoff never below Break soon on one score)
    t_in = tier_of(I, C[pick], rows, 'in')
    bs = buddy_stats(I, t_in, sel)
    N, note_n = pick_buddy(bs)
    hs = {g: hyst_stats(I, gp, rows, sel, g) for g in HYST_G}
    g, note_g = pick_gap(hs)
    return dict(C=C, e1_stats=st, e_from=best_m1 or 'none', e1=pick, e1_note='; '.join(x for x in (note_bd and f'b to d: {note_bd}', note) if x),
                buddy_stats={n: {k: v for k, v in b.items() if k != 'onsets'} for n, b in bs.items()}, buddy=N, buddy_note=note_n,
                hyst_stats=hs, gap=g, gap_note=note_g)


def buddy_heldout(I, tier, n_sess, sel=None):
    """Held-out Buddy check when each fold chose its own N: n_sess[session] = the N of the fold that tested it.
    Same counting as buddy_stats (tier before the hold)."""
    sel = np.ones(I.n, bool) if sel is None else np.asarray(sel, bool)
    rl = va.run_length(I, tier >= 3); n_row = np.asarray(n_sess)[I.tc]
    bl, bf = va._first_lead(I, rl >= n_row, I.mev)
    l3, f3 = va._first_lead(I, tier >= 3, I.mev)
    n_on = np.bincount(I.tc, weights=(rl == n_row).astype(float), minlength=I.n)
    ev, nev = sel & I.crosses, sel & ~I.crosses
    hrs = I.minutes / 60
    med = lambda x: float(np.median(x)) if len(x) else np.nan
    return {'Buddy check: event sessions, 1+ min before the event': float(np.mean(bf[ev] & (bl[ev] >= 1))),
            'Buddy check: median min before event': med(bl[ev & bf]),
            'Stop work: median min before event': med(l3[ev & f3]),
            'Buddy check per shift, sessions without event': float(va.SHIFT_H * n_on[nev].sum() / hrs[nev].sum()),
            'Sessions without event with a Buddy check': float(bf[nev].mean()),
            'Sessions without event with a Stop work': float(f3[nev].mean())}


def assemble(I, parts, fn):
    """Tier for every person of a split, each scored while held out: fn(fold index, part) -> tier on that fold's test rows."""
    tier = np.zeros(len(I.tc), int)
    for k, p in enumerate(parts):
        te = p['te']; tier[te] = fn(k, p)[te]
    return tier


# Wording
FAIL_WORDS = 'FAIL (not confirmed under the rule set before the run)'


def verb(ok):
    """PASS, or FAIL with the wording we use for every FAIL."""
    return 'PASS' if ok else FAIL_WORDS


# Leak test helpers
def perturb(t, people, seed=7, feats=FEATS, cols_shift=('mins_to_cross', 'mins_to_380')):
    """Copy of a minute table with only `people`'s rows changed: every input scaled and shifted at random, every known
    answer flipped, and minutes to the event moved by 7. Rows, order and everyone else's values are unchanged."""
    t2 = t.copy(); m = t2.pid.isin(people).values; rng = np.random.default_rng(seed); n = int(m.sum())
    for f in feats:
        t2.loc[m, f] = t2.loc[m, f].values * rng.uniform(0.5, 1.5, n) + rng.normal(0, 1, n)
    k = m & t2.y.notna().values
    t2.loc[k, 'y'] = 1.0 - t2.loc[k, 'y'].values
    for c in cols_shift:
        if c in t2:
            t2.loc[m, c] = t2.loc[m, c].values + 7.0
    return t2


def same(a, b):
    """Exactly equal (NaN equal to NaN) for arrays, numbers, dicts and lists."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, str) or a is None:
        return a == b
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind in 'fc':
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def count_values(x):
    if isinstance(x, dict):
        return sum(count_values(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(count_values(v) for v in x)
    if isinstance(x, str) or x is None:
        return 1
    return int(np.asarray(x).size)


def training_side14(I, Y, gsc, msc, gp, mp, ch, bsc=None):
    """Every value of one fold that is computed from training people: inner scores (GBm, M1 and, if given, B4),
    calibrated and smoothed scores, cutoffs, alert settings, and the E1, E2 and hysteresis choices with the numbers behind them."""
    tr = gsc['tr']
    out = {'GBm inner': gsc['inner'][tr], 'B4 inner': None if bsc is None else bsc['inner'][tr], 'GBm alert setting': str(gp['cfg']), 'GBm s_in': gp['s_in'][tr],
           'GBm cutoffs': [gp['cut_att'], gp['cut_break'], gp['cut_stop']],
           'M1 alert setting': str(mp['cfg']), 'M1 s_in': mp['s_in'][tr], 'M1 cutoffs': [mp['cut_att'], mp['cut_break']],
           'E1 pick': ch['e1'], 'E1 (e) from': ch['e_from'], 'E1 numbers': ch['e1_stats'],
           'E2 pick': str(ch['buddy']), 'E2 numbers': ch['buddy_stats'], 'hysteresis gap': str(ch['gap']), 'hysteresis numbers': ch['hyst_stats']}
    for h in M1_INNER_H:
        out[f'M1 inner {h}'] = msc['inner'][h][tr]
    for h in STOP_HS:
        out[f'M1 Stop {h} s_in'] = mp['stop'][h]['s_in'][tr]; out[f'M1 Stop {h} cutoff'] = mp['stop'][h]['cut']
    return out


# Netsu_15: tables, fits, bench maths
def full_table(df):
    """Every minute from minute 10 with its inputs, in bench order (session, minute). Inputs need no answer; the
    columns y, crosses and mins_to_cross come from netsu_bench.add_labels and are only used on the bench rows."""
    lab = nb.add_labels(df, 'new', 'session')
    f = pd.concat([nc.build_inputs(g) for _, g in lab.groupby('trial', sort=False)])
    F = f[f.tmin >= 10].sort_values(['trial', 'tmin']).reset_index(drop=True)
    F['bench'] = F.y.notna().values
    F['tc'] = pd.factorize(F.trial)[0]
    return F


def check_full_table(F, T, feats=FEATS):
    B = F[F.bench].reset_index(drop=True)
    assert len(B) == len(T) and (B.trial.values == T.trial.values).all() and np.array_equal(B.tmin.values, T.tmin.values)
    assert np.array_equal(B.y.values, T.y.values)
    assert np.array_equal(B[feats].values, T[feats].values, equal_nan=True)
    return True


def fold_fits(Ttr, feats, kind, folds, tables):
    """netsu_bench.evaluate's fits, line for line (training table Ttr, its bench rows, the same inner 4-fold person split),
    with every fitted model also scoring other tables: inner models score every row of their held-out training people,
    the fold's final model scores every row of the test people. tables: name -> minute table with a pid column."""
    pid, y = Ttr.pid.values, Ttr.y.values
    out = []
    for tr_p, te_p in folds:
        tr = np.isin(pid, tr_p); trI = np.flatnonzero(tr)
        inner = {k: np.full(len(t), np.nan) for k, t in tables.items()}
        for a, b in GroupKFold(4).split(trI, y[trI], pid[trI]):
            m = nb.make_model(kind, feats).fit(Ttr.iloc[trI[a]][feats], y[trI[a]])
            ho = np.unique(pid[trI[b]])
            for k, t in tables.items():
                r = np.isin(t.pid.values, ho)
                inner[k][r] = nc._score(m, t.loc[r, feats])
        m = nb.make_model(kind, feats).fit(Ttr.loc[tr, feats], y[tr])
        test = {}
        for k, t in tables.items():
            r = np.isin(t.pid.values, te_p)
            test[k] = np.full(len(t), np.nan); test[k][r] = nc._score(m, t.loc[r, feats])
        out.append(dict(tr_p=np.asarray(tr_p), te_p=np.asarray(te_p), inner=inner, test=test))
    return out


def bench_eval(T, fits, get):
    """netsu_bench.evaluate's maths (via netsu_tte.bench_eval) from scores already made. get(fold) -> (inner, test),
    both arrays over T's rows. Labels always come from T (corrupted copies keep every answer, checked)."""
    pid = T.pid.values
    sc = [dict(tr=np.isin(pid, f['tr_p']), te=np.isin(pid, f['te_p']), _f=f) for f in fits]
    return tt.bench_eval(T, SimpleNamespace(bench=np.ones(len(T), bool)), sc, lambda s: get(s['_f']))


def same_result(a, b):
    """Two bench results are the same: held-out scores, alerts, matched alerts and every metric."""
    return (np.allclose(a['oof'], b['oof'], rtol=0, atol=1e-12, equal_nan=True) and a['alerts'].equals(b['alerts'])
            and a['matched'].equals(b['matched']) and all(abs(a['metrics'][k] - b['metrics'][k]) < 1e-12 for k in a['metrics']))


def deploy_cut(T, inner, tr_mask):
    return nb.choose_cutoff(T, np.nan_to_num(np.where(tr_mask, inner, np.nan), nan=-np.inf), tr_mask)


# Netsu_15: personal adapter, version B
REF_MINUTES = 30                                   # first 30 scored minutes of the reference session


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def ref_map(F):
    """trial -> reference trial: the same person's session in their lowest-numbered other condition (None if the person
    has no other session). Uses person and condition numbers only."""
    s = F.groupby('trial', sort=False).agg(pid=('pid', 'first'), cond=('cond', 'first'))
    ref = {}
    for tr, r in s.iterrows():
        o = s[(s.pid == r.pid) & (s.cond != r.cond)]
        ref[tr] = o.cond.idxmin() if len(o) else None
    return ref


def first_minutes(F, n=REF_MINUTES):
    """trial -> row numbers of its first n minutes from minute 10 (the band scores from minute 10). No answer is read."""
    return {tr: ix[:n] for tr, ix in F.groupby('trial', sort=False).indices.items()}


def adapter_fold(F, ref, first, f, people_key='F'):
    """Version B for one outer fold. z = logit of GBm's score. For a scored session s of person p with reference r:
    adjusted z = z - mean z over r's first 30 scored minutes + the training-population mean of that same quantity.
    Training side: inner out-of-fold scores; the population mean is the mean over training people's sessions that have
    a reference. Test side: the fold's final model, the test person's own reference. A session never serves as its own
    reference (r is another condition), so the reference is not scored in that session's pass. Sessions without a
    reference keep GBm's score (no shift). Returns adjusted inner and test arrays over F's rows, the population mean,
    and the per-session shifts."""
    trial = F.trial.values; pid = F.pid.values
    z_in, z_te = logit(f['inner'][people_key]), logit(f['test'][people_key])
    z_in[np.isnan(f['inner'][people_key])] = np.nan; z_te[np.isnan(f['test'][people_key])] = np.nan
    sess = pd.Series(F.pid.values, index=F.trial.values).groupby(level=0).first()
    tr_s = [s for s in sess.index if sess[s] in set(f['tr_p'].tolist())]
    te_s = [s for s in sess.index if sess[s] in set(f['te_p'].tolist())]
    off_in = {s: float(np.mean(z_in[first[ref[s]]])) for s in tr_s if ref[s] is not None}
    pop = float(np.mean(list(off_in.values())))
    off_te = {s: float(np.mean(z_te[first[ref[s]]])) for s in te_s if ref[s] is not None}
    shift_in = pd.Series({s: (pop - off_in[s]) if s in off_in else 0.0 for s in tr_s})
    shift_te = pd.Series({s: (pop - off_te[s]) if s in off_te else 0.0 for s in te_s})
    a_in = z_in + pd.Series(trial).map(shift_in).fillna(0.0).values
    a_te = z_te + pd.Series(trial).map(shift_te).fillna(0.0).values
    return dict(inner=a_in, test=a_te, pop=pop, off_in=off_in, off_te=off_te,
                no_ref=[s for s in tr_s + te_s if ref[s] is None])


def training_side15(T, F, fits_clean, fits_drop, adapt, k=0):
    """Every value of fold k computed from training people: inner scores (clean GBm on every table it scores, GBm
    trained with dropout on every table), the three deployable cutoffs, and the adapter's training offsets and mean."""
    fc, fd, ad = fits_clean[k], fits_drop[k], adapt[k]
    trT = np.isin(T.pid.values, fc['tr_p']); trF = np.isin(F.pid.values, fc['tr_p'])
    b = F.bench.values
    out = {}
    for name, t in fc['inner'].items():
        r = trF if len(t) == len(F) else trT
        out[f'clean inner {name}'] = t[r]
    for name, t in fd['inner'].items():
        out[f'dropout inner {name}'] = t[trT]
    out['clean cutoff'] = deploy_cut(T, fc['inner']['F'][b], trT)
    out['dropout cutoff'] = deploy_cut(T, fd['inner']['d10'], trT)
    out['adapter inner'] = ad['inner'][trF]
    out['adapter offsets'] = [ad['off_in'][s] for s in sorted(ad['off_in'])]
    out['adapter mean'] = ad['pop']
    out['adapter cutoff'] = deploy_cut(T, ad['inner'][b], trT)
    return out
