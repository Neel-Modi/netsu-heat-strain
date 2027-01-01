"""netsu_core.py: the shared code for our first notebooks (Netsu_01 to 06, the old test setup).

It downloads PROSPIE and checks its MD5, makes the yes/no label for each minute (does core temperature
reach 38.5 C within the next 30 minutes), builds the 23 inputs a wristband could measure, and runs our
test, which splits by person and sets the alert cutoff on training people only. The baselines are here too.

Logistic regression on all 23 inputs gives AUROC 0.860 and 56% false alarms. Running this file prints that.
"""
import os, hashlib, urllib.request
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

SEED = 42
THRESH = 38.5            # stop-work core temperature (C)
PROSPIE_URL = 'https://ndownloader.figshare.com/files/47227096'
PROSPIE_MD5 = 'cdbdb0795d3c5d2923d199466513c163'

COLUMNS = ['cond','time','event','pid','sex','age','mass','height','bodyfat','vo2peak','acclim','trained','clothing',
 'env_rh','env_t','wind','tfront','rhfront','tback','rhback','workrest','vo2','speed','grade','solar','sol1','sol2','sol3',
 'sweatL','core','dcore','sk_abdomen','sk_calf','sk_chest','sk_foot','sk_hand','sk_head','sk_lowerarm','sk_lowerback',
 'sk_thigh','sk_upperarm','sk_upperback','ins_skin','tamb_neck','br','hr','hrtype','TS','TC','TP','SW','RPE',
 'rr_m','sdrr_m','rmssd_m','rr_s','sdrr_s','rmssd_s']

# WBGT (site heat index) per condition, from the PROSPIE 'Conditions' sheet. Used only by the B1 baseline.
WBGT = {1: 31.85, 2: 30.12, 3: 31.85, 6: 20.95, 7: 29.45, 8: 29.45, 9: 28.75, 10: 29.13, 11: 31.85}

# The 23 inputs: column -> (plain name, group)
INPUTS = {
  'env_t_f':       ('Air temperature',                      'Environment'),
  'env_rh_f':      ('Humidity',                             'Environment'),
  'solar_on':      ('Sun lamp on',                          'Environment'),
  'heat_cum':      ('Heat built up so far',                 'Environment'),
  'elapsed':       ('Minutes into the shift',               'Time'),
  'hr_f':          ('Heart rate now',                       'Heart rate'),
  'sk_lowerarm_f': ('Wrist skin temp now',                  'Wrist skin temp'),
  'work':          ('Working right now',                    'Work pattern'),
  'hr_dbase':      ('Heart rate above own resting rate',    'Heart rate'),
  'wr_dbase':      ('Wrist skin temp above own resting',    'Wrist skin temp'),
  'hr_m10':        ('Heart rate, 10-min average',           'Heart rate'),
  'hr_m30':        ('Heart rate, 30-min average',           'Heart rate'),
  'hr_m60':        ('Heart rate, 60-min average',           'Heart rate'),
  'wr_m10':        ('Wrist skin temp, 10-min average',      'Wrist skin temp'),
  'wr_m30':        ('Wrist skin temp, 30-min average',      'Wrist skin temp'),
  'wr_m60':        ('Wrist skin temp, 60-min average',      'Wrist skin temp'),
  'wr_slope10':    ('Wrist skin temp rising, last 10 min',  'Wrist skin temp'),
  'wr_slope30':    ('Wrist skin temp rising, last 30 min',  'Wrist skin temp'),
  'hr_slope10':    ('Heart rate rising, last 10 min',       'Heart rate'),
  'hr_slope30':    ('Heart rate rising, last 30 min',       'Heart rate'),
  'work_cum':      ('Minutes worked so far',                'Work pattern'),
  'work_30':       ('Minutes worked, last 30 min',          'Work pattern'),
  'mins_in_state': ('Minutes since last switch work/rest',  'Work pattern'),
}
FULL = list(INPUTS)
NAME = {k: v[0] for k, v in INPUTS.items()}
GROUP = {k: v[1] for k, v in INPUTS.items()}
ENV = ['env_t_f', 'env_rh_f', 'solar_on', 'elapsed', 'heat_cum']          # H1 control set
INST = ENV + ['hr_f', 'sk_lowerarm_f', 'work']                           # "right now" set


def load_prospie(fn='prospie_v3.xlsx'):
    """Download PROSPIE once, check its MD5, return a clean minute-level DataFrame."""
    if not os.path.exists(fn):
        urllib.request.urlretrieve(PROSPIE_URL, fn)
    assert hashlib.md5(open(fn, 'rb').read()).hexdigest() == PROSPIE_MD5, 'PROSPIE file does not match figshare'
    raw = pd.read_excel(fn, sheet_name='Data', header=None)
    df = raw.iloc[2:].copy(); df.columns = COLUMNS            # two-row header in the file
    for c in COLUMNS:
        if c != 'time':
            df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.replace(9999, np.nan)                              # 9999 = missing
    df['tmin'] = df['time'].map(lambda t: t.hour * 60 + t.minute + t.second / 60)
    df['trial'] = df.pid.astype(int).astype(str) + '_c' + df.cond.astype(int).astype(str)
    return df.drop(columns='time').sort_values(['trial', 'tmin']).reset_index(drop=True)


def add_labels(df, horizon=30, thresh=THRESH):
    """y=1 if core reaches thresh within `horizon` min, 0 if not, NaN if unknowable (already crossed,
    or the last `horizon` minutes of a trial that never crosses)."""
    out = []
    for _, g in df.groupby('trial', sort=False):
        g = g.copy(); core, t = g.core.values, g.tmin.values
        idx = np.flatnonzero(core >= thresh); t_cross = t[idx[0]] if len(idx) else np.nan
        y = np.full(len(g), np.nan)
        for i in range(len(g)):
            if not np.isnan(t_cross):
                if t[i] < t_cross:
                    y[i] = 1.0 if t_cross - t[i] <= horizon else 0.0
            elif t[i] + horizon <= t[-1]:
                y[i] = 0.0
        g['y'], g['crosses'], g['mins_to_cross'] = y, not np.isnan(t_cross), t_cross - g.tmin
        g['trial_peak'] = np.nanmax(core)
        out.append(g)
    return pd.concat(out)


def build_inputs(g):
    """The 23 inputs for ONE trial. Uses only current and past minutes (forward-fill max 5 min)."""
    g = g.copy()
    g['work'] = (g.workrest == 1).astype(int); g['solar_on'] = (g.solar == 2).astype(int)
    for c in ['hr', 'sk_lowerarm', 'env_t', 'env_rh']:
        g[c + '_f'] = g[c].ffill(limit=5)
    base = g[g.tmin < 10]                                       # personal resting baseline
    g['hr_dbase'] = g.hr_f - base.hr.mean(); g['wr_dbase'] = g.sk_lowerarm_f - base.sk_lowerarm.mean()
    for w in (10, 30, 60):
        g[f'hr_m{w}'] = g.hr_f.rolling(w, min_periods=3).mean()
        g[f'wr_m{w}'] = g.sk_lowerarm_f.rolling(w, min_periods=3).mean()
    for w in (10, 30):
        g[f'wr_slope{w}'] = (g.sk_lowerarm_f - g.sk_lowerarm_f.shift(w)) / w * 60
        g[f'hr_slope{w}'] = (g.hr_f - g.hr_f.shift(w)) / w * 60
    g['work_cum'] = g.work.cumsum(); g['work_30'] = g.work.rolling(30, min_periods=1).sum()
    g['mins_in_state'] = g.groupby((g.work != g.work.shift()).cumsum()).cumcount()
    g['heat_cum'] = (g.env_t_f.clip(lower=25) - 25).cumsum() / 60
    g['elapsed'] = g.tmin
    g['wbgt_site'] = g.cond.map(WBGT) + g.tmin * 1e-4         # B1 baseline only (tiny term breaks ties)
    return g


def make_table(df, horizon=30):
    """Modelling table: one row per usable minute (first 10 baseline minutes and unknown labels dropped)."""
    lab = add_labels(df, horizon)
    f = pd.concat([build_inputs(g) for _, g in lab.groupby('trial', sort=False)])
    return f[(f.tmin >= 10) & f.y.notna()].reset_index(drop=True)


# Baselines
class Rule(BaseEstimator, ClassifierMixin):
    """Baseline with no learning: the risk score is one column."""
    def __init__(self, col=None): self.col = col
    def fit(self, X, y): self.classes_ = np.array([0, 1]); return self
    def predict_proba(self, X):
        s = X[self.col].fillna(X[self.col].median()).values
        return np.c_[-s, s]


def logreg(C=1.0, penalty='l2'):
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                         LogisticRegression(C=C, penalty=penalty, solver='liblinear' if penalty == 'l1' else 'lbfgs',
                                            max_iter=3000, class_weight='balanced'))


# Fair test bench
OUTER, INNER = GroupKFold(5), GroupKFold(4)


def _score(m, X):
    return m.predict_proba(X)[:, 1] if hasattr(m, 'predict_proba') else m.decision_function(X)


def first_alerts(sub, s, thr):
    rows = []
    for _, g in sub.assign(_s=s).groupby('trial', sort=False):
        on = g._s.values >= thr; i = int(np.argmax(on)) if on.any() else None; cr = bool(g.crosses.iloc[0])
        rows.append(dict(crosses=cr, fired=i is not None, peak=g.trial_peak.iloc[0],
                         lead=g.mins_to_cross.values[i] if (cr and i is not None) else 0.0))
    return pd.DataFrame(rows)


def choose_cutoff(sub, s, target=0.80, min_lead=15):
    """Highest cutoff that still warns `target` share of crossing trials at least `min_lead` minutes early."""
    for thr in np.quantile(s, np.linspace(0.995, 0.05, 120)):
        a = first_alerts(sub, s, thr)
        if (a[a.crosses].lead >= min_lead).mean() >= target:
            return thr
    return np.quantile(s, 0.05)


def evaluate(name, model, feats, data, return_scores=False):
    """5 folds split by participant; alert cutoff chosen on an inner split of TRAINING people only."""
    oof, ev = np.zeros(len(data)), []
    for tr, te in OUTER.split(data, data.y, data.pid):
        dtr = data.iloc[tr].reset_index(drop=True); inner = np.zeros(len(dtr))
        for a, b in INNER.split(dtr, dtr.y, dtr.pid):
            inner[b] = _score(clone(model).fit(dtr.loc[a, feats], dtr.y[a]), dtr.loc[b, feats])
        thr = choose_cutoff(dtr, inner)
        oof[te] = _score(clone(model).fit(dtr[feats], dtr.y), data.iloc[te][feats])
        ev.append(first_alerts(data.iloc[te], oof[te], thr))
    ev = pd.concat(ev); c, nc = ev[ev.crosses], ev[~ev.crosses]
    r = {'Approach': name, 'Inputs': len(feats), 'AUROC': roc_auc_score(data.y, oof),
         'Warned 15+ min': (c.lead >= 15).mean(), 'Median warning (min)': float(np.median(c.lead[c.lead > 0])),
         'False alarms': nc.fired.mean(), 'False alarms, near misses': nc[nc.peak >= 38.0].fired.mean(),
         'False alarms, clearly safe': nc[nc.peak < 38.0].fired.mean()}
    return (r, oof) if return_scores else r


if __name__ == '__main__':
    df = load_prospie(); data = make_table(df)
    print(len(data), 'minutes |', data.pid.nunique(), 'people')
    print(evaluate('B4 Logistic regression', logreg(), FULL, data))
