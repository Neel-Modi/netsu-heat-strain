"""netsu_bakeoff.py: the model comparison for Netsu_04.

Every model gets the same number of random settings (N_CONFIGS). Each setting is scored on an inner
split of the training people only, and the outer test is a 5-fold split by person. After that, each
model's best setting is rerun on 10 reshuffled splits and on leave-one-person-out.
Results are saved after every model, so a run that disconnects can pick up where it stopped.
"""
import os, pickle, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, netsu_core as nc
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier, AdaBoostClassifier,
                              HistGradientBoostingClassifier)
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score

S = nc.SEED
N_CONFIGS = 20          # random settings tried per model (same budget for every model)
N_RESHUFFLE = 10        # extra 5-fold person splits for the stability check
OUT = 'bakeoff_results'
JOBS = os.cpu_count()
try:
    import torch
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
except ImportError:
    DEVICE = 'cpu'


# Data
def load():
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists('table.pkl'):
        return pd.read_pickle('table.pkl')
    df = nc.load_prospie(); lab = nc.add_labels(df)
    full = pd.concat([nc.build_inputs(g) for _, g in lab.groupby('trial', sort=False)]).reset_index(drop=True)
    full['solar_on'] = full['solar_on'].astype(float); full['full_row'] = np.arange(len(full))
    data = full[(full.tmin >= 10) & full.y.notna()].reset_index(drop=True); data['row_id'] = np.arange(len(data))
    full.to_pickle('full.pkl'); data.to_pickle('table.pkl')
    return data


SEQ_COLS = ['hr_f', 'hr_dbase', 'sk_lowerarm_f', 'wr_dbase', 'env_t_f', 'env_rh_f', 'solar_on', 'work']
MAXWIN = 90
_SEQ = None


def seq_tensor():
    """Last 90 minutes of the raw signals for every modelling row (+ a 'minute present' channel)."""
    global _SEQ
    if _SEQ is None:
        if os.path.exists('seq.npy'):
            _SEQ = np.load('seq.npy')
        else:
            full, data = pd.read_pickle('full.pkl'), pd.read_pickle('table.pkl')
            V = full[SEQ_COLS].astype(float).values; starts = full.groupby('trial').full_row.transform('min').values
            out = np.zeros((len(data), MAXWIN, len(SEQ_COLS) + 1), dtype=np.float32)
            for k, r in enumerate(data.full_row.values):
                lo = max(starts[r], r - MAXWIN + 1); w = V[lo:r + 1]
                out[k, MAXWIN - len(w):, :-1] = w; out[k, MAXWIN - len(w):, -1] = 1
            _SEQ = np.nan_to_num(out); np.save('seq.npy', _SEQ)
    return _SEQ


# Sequence models (time-series option)
class SeqNet(BaseEstimator, ClassifierMixin):
    """LSTM, GRU, 1D CNN or small Transformer reading the raw last `window` minutes. X = DataFrame with row_id."""
    def __init__(self, kind='lstm', window=60, hidden=32, layers=1, dropout=0.1, lr=1e-3, epochs=15):
        self.kind, self.window, self.hidden, self.layers, self.dropout, self.lr, self.epochs = kind, window, hidden, layers, dropout, lr, epochs

    def _net(self, c):
        import torch, torch.nn as nn
        h, L, d, kind, w = self.hidden, self.layers, self.dropout, self.kind, self.window

        class N(nn.Module):
            def __init__(s):
                super().__init__()
                if kind in ('lstm', 'gru'):
                    R = nn.LSTM if kind == 'lstm' else nn.GRU
                    s.r = R(c, h, num_layers=L, batch_first=True, dropout=d if L > 1 else 0)
                elif kind == 'cnn':
                    mods, ch = [], c
                    for i in range(L + 1):
                        mods += [nn.Conv1d(ch, h, 5, padding=2 * 2 ** i, dilation=2 ** i), nn.ReLU(), nn.Dropout(d)]; ch = h
                    s.r = nn.Sequential(*mods)
                else:
                    s.inp = nn.Linear(c, h); s.pos = nn.Parameter(torch.zeros(1, w, h))
                    s.r = nn.TransformerEncoder(nn.TransformerEncoderLayer(h, 4, 2 * h, d, batch_first=True), L)
                s.o = nn.Sequential(nn.Dropout(d), nn.Linear(2 * h, 1))

            def forward(s, x):
                m = x[:, :, -1:]
                if kind in ('lstm', 'gru'):
                    z, _ = s.r(x)
                elif kind == 'cnn':
                    z = s.r(x.transpose(1, 2)).transpose(1, 2)
                else:
                    z = s.r(s.inp(x) + s.pos, src_key_padding_mask=(m[:, :, 0] == 0) & (torch.arange(x.shape[1], device=x.device) < x.shape[1] - 1))
                pooled = (z * m).sum(1) / m.sum(1).clamp(min=1)
                return s.o(torch.cat([z[:, -1], pooled], 1)).squeeze(-1)
        return N()

    def _get(self, X):
        A = seq_tensor()[X.row_id.values][:, -self.window:, :].copy()
        m = A[:, :, -1:] > 0
        A[:, :, :-1] = np.where(m, (A[:, :, :-1] - self.mu_) / self.sd_, 0)
        return A.astype(np.float32)

    def fit(self, X, y):
        import torch
        torch.manual_seed(S); torch.set_num_threads(1)
        A = seq_tensor()[X.row_id.values][:, -self.window:, :]; m = A[:, :, -1:] > 0
        self.mu_ = (A[:, :, :-1] * m).sum((0, 1)) / m.sum()
        self.sd_ = np.sqrt((((A[:, :, :-1] - self.mu_) ** 2) * m).sum((0, 1)) / m.sum()) + 1e-6
        A = self._get(X); y = np.asarray(y, dtype=np.float32)
        self.net_ = self._net(A.shape[2]).to(DEVICE)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=1e-3)
        lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - y.mean()) / y.mean(), device=DEVICE))
        Xt, yt = torch.tensor(A, device=DEVICE), torch.tensor(y, device=DEVICE); g = torch.Generator().manual_seed(S)
        self.net_.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(yt), generator=g).to(DEVICE)
            for i in range(0, len(yt), 256):
                b = perm[i:i + 256]; opt.zero_grad(); lossf(self.net_(Xt[b]), yt[b]).backward(); opt.step()
        self.classes_ = np.array([0, 1]); return self

    def predict_proba(self, X):
        import torch
        self.net_.eval(); out = []
        with torch.no_grad():
            A = torch.tensor(self._get(X), device=DEVICE)
            for i in range(0, len(A), 2048): out.append(self.net_(A[i:i + 2048]).cpu().numpy())
        p = 1 / (1 + np.exp(-np.concatenate(out))); return np.c_[1 - p, p]


# Models + search spaces
def pipe(m, scale=True):
    return make_pipeline(SimpleImputer(strategy='median'), *([StandardScaler()] if scale else []), m)

lu = lambda r, a, b: float(np.exp(r.uniform(np.log(a), np.log(b))))      # log-uniform
ch = lambda r, xs: xs[r.integers(len(xs))]
POS_W = None   # set in build_spaces (negatives / positives)


def build_spaces(data):
    global POS_W
    POS_W = float((data.y == 0).sum() / (data.y == 1).sum())
    sp = {
     'B4 Logistic regression': (None, None),     # the fixed bar: never tuned
     'Logistic (tuned)': (lambda p: pipe(LogisticRegression(C=p['C'], penalty=p['pen'], solver='liblinear', class_weight='balanced', max_iter=5000)),
                          lambda r: dict(C=lu(r, 1e-3, 1e2), pen=ch(r, ['l1', 'l2']))),
     'Naive Bayes': (lambda p: pipe(GaussianNB(var_smoothing=p['vs'])), lambda r: dict(vs=lu(r, 1e-12, 1e-1))),
     'LDA': (lambda p: pipe(LinearDiscriminantAnalysis(solver='lsqr', shrinkage=p['sh'])), lambda r: dict(sh=float(r.uniform(0, 1)))),
     'KNN': (lambda p: pipe(KNeighborsClassifier(p['k'], weights=p['w'], p=p['p'])),
             lambda r: dict(k=int(r.integers(5, 300)), w=ch(r, ['uniform', 'distance']), p=ch(r, [1, 2]))),
     'Decision tree': (lambda p: pipe(DecisionTreeClassifier(max_depth=p['d'], min_samples_leaf=p['leaf'], criterion=p['c'], class_weight='balanced', random_state=S), False),
                       lambda r: dict(d=int(r.integers(2, 13)), leaf=int(r.integers(5, 300)), c=ch(r, ['gini', 'entropy']))),
     'Random forest': (lambda p: pipe(RandomForestClassifier(400, max_depth=p['d'], min_samples_leaf=p['leaf'], max_features=p['mf'], class_weight='balanced', n_jobs=1, random_state=S), False),
                       lambda r: dict(d=ch(r, [None, 5, 8, 12, 20]), leaf=int(r.integers(1, 100)), mf=ch(r, ['sqrt', 0.3, 0.5, 0.8]))),
     'Extra trees': (lambda p: pipe(ExtraTreesClassifier(400, max_depth=p['d'], min_samples_leaf=p['leaf'], max_features=p['mf'], class_weight='balanced', n_jobs=1, random_state=S), False),
                     lambda r: dict(d=ch(r, [None, 5, 8, 12, 20]), leaf=int(r.integers(1, 100)), mf=ch(r, ['sqrt', 0.3, 0.5, 0.8]))),
     'AdaBoost': (lambda p: pipe(AdaBoostClassifier(DecisionTreeClassifier(max_depth=p['d']), n_estimators=p['n'], learning_rate=p['lr'], random_state=S), False),
                  lambda r: dict(d=int(r.integers(1, 4)), n=int(r.integers(50, 500)), lr=lu(r, 0.01, 1.0))),
     'Gradient boosting (sklearn)': (lambda p: HistGradientBoostingClassifier(max_iter=p['n'], learning_rate=p['lr'], max_depth=p['d'], min_samples_leaf=p['leaf'], l2_regularization=p['l2'], class_weight='balanced', random_state=S),
                  lambda r: dict(n=int(r.integers(100, 600)), lr=lu(r, 0.01, 0.3), d=int(r.integers(2, 9)), leaf=int(r.integers(10, 200)), l2=lu(r, 1e-3, 10))),
     'SVM (RBF)': (lambda p: pipe(SVC(C=p['C'], gamma=p['g'], class_weight='balanced')),
                   lambda r: dict(C=lu(r, 0.01, 100), g=ch(r, ['scale', lu(r, 1e-3, 1)]))),
     'Neural net (MLP)': (lambda p: pipe(MLPClassifier(p['h'], alpha=p['a'], learning_rate_init=p['lr'], early_stopping=True, max_iter=500, random_state=S)),
                          lambda r: dict(h=ch(r, [(16,), (32,), (64,), (32, 16), (64, 32), (128, 64)]), a=lu(r, 1e-5, 1e-1), lr=lu(r, 1e-4, 1e-2))),
    }
    try:
        from xgboost import XGBClassifier
        sp['XGBoost'] = (lambda p: XGBClassifier(n_estimators=p['n'], learning_rate=p['lr'], max_depth=p['d'], subsample=p['ss'], colsample_bytree=p['cs'],
                                                 min_child_weight=p['mcw'], reg_lambda=p['l2'], scale_pos_weight=p['spw'], eval_metric='logloss', n_jobs=1, random_state=S),
                         lambda r: dict(n=int(r.integers(100, 600)), lr=lu(r, 0.01, 0.3), d=int(r.integers(2, 9)), ss=float(r.uniform(0.5, 1)),
                                        cs=float(r.uniform(0.5, 1)), mcw=lu(r, 1, 20), l2=lu(r, 1e-3, 10), spw=POS_W))
    except ImportError: pass
    try:
        from lightgbm import LGBMClassifier
        sp['LightGBM'] = (lambda p: LGBMClassifier(n_estimators=p['n'], learning_rate=p['lr'], num_leaves=p['nl'], subsample=p['ss'], subsample_freq=1,
                                                   colsample_bytree=p['cs'], min_child_samples=p['mcs'], reg_lambda=p['l2'], class_weight='balanced', n_jobs=1, random_state=S, verbose=-1),
                          lambda r: dict(n=int(r.integers(100, 600)), lr=lu(r, 0.01, 0.3), nl=int(r.integers(4, 64)), ss=float(r.uniform(0.5, 1)),
                                         cs=float(r.uniform(0.5, 1)), mcs=int(r.integers(10, 200)), l2=lu(r, 1e-3, 10)))
    except ImportError: pass
    try:
        from catboost import CatBoostClassifier
        sp['CatBoost'] = (lambda p: CatBoostClassifier(iterations=p['n'], learning_rate=p['lr'], depth=p['d'], l2_leaf_reg=p['l2'], auto_class_weights='Balanced',
                                                       thread_count=1, random_seed=S, verbose=0),
                          lambda r: dict(n=int(r.integers(100, 600)), lr=lu(r, 0.01, 0.3), d=int(r.integers(2, 9)), l2=lu(r, 1, 10)))
    except ImportError: pass
    try:
        from interpret.glassbox import ExplainableBoostingClassifier
        sp['Explainable boosting (EBM)'] = (lambda p: ExplainableBoostingClassifier(interactions=p['i'], learning_rate=p['lr'], max_bins=p['b'], outer_bags=4, n_jobs=1, random_state=S),
                                            lambda r: dict(i=int(r.integers(0, 11)), lr=lu(r, 0.005, 0.1), b=ch(r, [64, 128, 256])))
    except ImportError: pass
    for kind, label in [('lstm', 'LSTM'), ('gru', 'GRU'), ('cnn', '1D CNN'), ('transformer', 'Transformer')]:
        sp[f'{label} (raw minutes)'] = ((lambda k: lambda p: SeqNet(k, **p))(kind),
                                        lambda r: dict(window=ch(r, [30, 60, 90]), hidden=ch(r, [16, 32, 64]), layers=ch(r, [1, 2]),
                                                       dropout=float(r.uniform(0, 0.3)), lr=lu(r, 3e-4, 3e-3), epochs=ch(r, [10, 20, 30])))
    if DEVICE == 'cuda':
        try:
            from tabpfn import TabPFNClassifier
            sp['TabPFN (pretrained, no tuning)'] = (lambda p: pipe(TabPFNClassifier(device='cuda', random_state=S), False), None)
        except ImportError: pass
    return sp


def make(name, sp, p):
    build, _ = sp[name]
    return nc.logreg() if build is None else build(p)


def configs(name, sp):
    build, space = sp[name]
    if space is None: return [{}]
    r = np.random.default_rng(S + sum(map(ord, name)))
    return [space(r) for _ in range(N_CONFIGS)]


def feats_of(name):
    return ['row_id'] if 'raw minutes' in name else nc.FULL


def is_gpu(name):
    return ('raw minutes' in name or 'TabPFN' in name) and DEVICE == 'cuda'


# Fair test helpers
def _fit_score(name, sp, p, data, tr, te, F):
    m = make(name, sp, p).fit(data.loc[tr, F], data.y[tr])
    return nc._score(m, data.loc[te, F])


def trial_alerts(data, s, thr):
    out = []
    for t, g in data.assign(_s=s).groupby('trial', sort=False):
        on = g._s.values >= thr; i = int(np.argmax(on)) if on.any() else None; cr = bool(g.crosses.iloc[0])
        out.append(dict(trial=t, pid=g.pid.iloc[0], crosses=cr, fired=i is not None, peak=g.trial_peak.iloc[0],
                        lead=g.mins_to_cross.values[i] if (cr and i is not None) else 0.0))
    return pd.DataFrame(out)


def fa_at_bar(sub, s):
    a = trial_alerts(sub, s, nc.choose_cutoff(sub, s)); return a[~a.crosses].fired.mean()


class PersonShuffleSplit:
    def __init__(self, k=5, seed=0): self.k, self.seed = k, seed
    def split(self, X, y, groups):
        g = np.asarray(groups); ppl = np.random.default_rng(self.seed).permutation(np.unique(g))
        for f in range(self.k):
            te = np.isin(g, ppl[f::self.k]); yield np.flatnonzero(~te), np.flatnonzero(te)


# Phase A: nested tuning
def phase_a(name, sp, data):
    f = f'{OUT}/A_{name}.pkl'
    if os.path.exists(f): return pickle.load(open(f, 'rb'))
    t0 = time.time(); F = feats_of(name); C = configs(name, sp); folds = []
    outer = list(GroupKFold(5).split(data, data.y, data.pid))
    jobs = []
    for k, (tr, te) in enumerate(outer):
        dtr = data.iloc[tr].reset_index(drop=True)
        for a, b in nc.INNER.split(dtr, dtr.y, dtr.pid):
            for ci in range(len(C)): jobs.append((k, ci, tr[a], tr[b]))
    nj = 1 if is_gpu(name) else JOBS
    out = Parallel(n_jobs=nj)(delayed(_fit_score)(name, sp, C[ci], data, a, b, F) for (k, ci, a, b) in jobs)
    inner = {}
    for (k, ci, a, b), s in zip(jobs, out):
        inner.setdefault((k, ci), {}).update(dict(zip(b, s)))
    obj = np.zeros((5, len(C)))
    for k, (tr, te) in enumerate(outer):
        dtr = data.iloc[tr].reset_index(drop=True)
        for ci in range(len(C)):
            s = np.array([inner[(k, ci)][i] for i in tr])
            obj[k, ci] = fa_at_bar(dtr, s) - 0.01 * roc_auc_score(dtr.y, s)   # fewest false alarms, AUROC breaks ties
    best = obj.argmin(1)
    finals = Parallel(n_jobs=nj)(delayed(_fit_score)(name, sp, C[best[k]], data, tr, te, F) for k, (tr, te) in enumerate(outer))
    for k, (tr, te) in enumerate(outer):
        folds.append(dict(tr=tr, te=te, test=finals[k], inner=np.array([inner[(k, best[k])][i] for i in tr]), cfg=C[best[k]]))
    res = dict(folds=folds, configs=C, obj=obj, overall_best=C[int(obj.mean(0).argmin())], minutes=(time.time() - t0) / 60)
    pickle.dump(res, open(f, 'wb')); return res


# Phase B: stability (overall best setting)
def phase_b(name, sp, data, cfg):
    f = f'{OUT}/B_{name}.pkl'
    if os.path.exists(f): return pickle.load(open(f, 'rb'))
    t0 = time.time(); F = feats_of(name)
    schemes = {f'reshuffle {s}': PersonShuffleSplit(5, s) for s in range(1, N_RESHUFFLE + 1)}
    schemes['leave one person out'] = LeaveOneGroupOut()
    jobs = [(sn, tr, te) for sn, sp_ in schemes.items() for tr, te in sp_.split(data, data.y, data.pid)]
    nj = 1 if is_gpu(name) else JOBS
    out = Parallel(n_jobs=nj)(delayed(_fit_score)(name, sp, cfg, data, tr, te, F) for sn, tr, te in jobs)
    oof = {sn: np.zeros(len(data)) for sn in schemes}
    for (sn, tr, te), s in zip(jobs, out): oof[sn][te] = s
    res = {sn: fa_at_bar(data, o) for sn, o in oof.items()}
    res['_auroc'] = {sn: roc_auc_score(data.y, o) for sn, o in oof.items()}; res['_minutes'] = (time.time() - t0) / 60
    pickle.dump(res, open(f, 'wb')); return res


# Reports
def report_a(A, data):
    H, M, AL = [], [], {}
    for n, r in A.items():
        oof, al = np.zeros(len(data)), []
        for f in r['folds']:
            dtr = data.iloc[f['tr']].reset_index(drop=True); oof[f['te']] = f['test']
            al.append(trial_alerts(data.iloc[f['te']], f['test'], nc.choose_cutoff(dtr, f['inner'])))
        a = pd.concat(al); c, x = a[a.crosses], a[~a.crosses]
        H.append({'Approach': n, 'AUROC': roc_auc_score(data.y, oof), 'Warned 15+ min': (c.lead >= 15).mean(),
                  'Median warning (min)': float(np.median(c.lead[c.lead > 0])), 'False alarms': x.fired.mean(),
                  'Near misses': x[x.peak >= 38].fired.mean(), 'Clearly safe': x[x.peak < 38].fired.mean()})
        am = trial_alerts(data, oof, nc.choose_cutoff(data, oof)); AL[n] = am; cm, xm = am[am.crosses], am[~am.crosses]
        M.append({'Approach': n, 'Warned 15+ min': (cm.lead >= 15).mean(), 'Median warning (min)': float(np.median(cm.lead[cm.lead > 0])),
                  'False alarms': xm.fired.mean(), 'Alerted, never hit 38.5 C (of 64)': int(xm.fired.sum())})
    base = AL['B4 Logistic regression']
    for m in M:
        m['95% range vs B4'] = '' if m['Approach'].startswith('B4') else boot(AL[m['Approach']], base)
    return pd.DataFrame(H).set_index('Approach'), pd.DataFrame(M).set_index('Approach')


def boot(a, base, n=2000):
    ok = ~base.crosses.values; d = (a.fired.values.astype(int) - base.fired.values.astype(int))[ok]; pid = base.pid.values[ok]
    ppl = np.unique(base.pid); rng = np.random.default_rng(S); idx = {p: np.flatnonzero(pid == p) for p in ppl}; out = []
    for _ in range(n):
        k = np.concatenate([idx[p] for p in rng.choice(ppl, len(ppl))])
        if len(k): out.append(d[k].mean())
    lo, hi = np.percentile(out, [2.5, 97.5]); return f'{lo*100:+.0f} to {hi*100:+.0f} pts'


def combo(names, A, data, how):
    """Stack (logistic model on standardized base scores, built on training people) or blend (plain average)."""
    folds = []
    for k in range(5):
        I = np.c_[[A[n]['folds'][k]['inner'] for n in names]].T; T = np.c_[[A[n]['folds'][k]['test'] for n in names]].T
        mu, sd = I.mean(0), I.std(0) + 1e-9; I, T = (I - mu) / sd, (T - mu) / sd
        f0 = A[names[0]]['folds'][k]; dtr = data.iloc[f0['tr']].reset_index(drop=True)
        if how == 'blend':
            inner, test = I.mean(1), T.mean(1)
        else:
            inner = np.zeros(len(dtr))
            for a, b in nc.INNER.split(dtr, dtr.y, dtr.pid):
                inner[b] = LogisticRegression(C=0.1, class_weight='balanced').fit(I[a], dtr.y[a]).decision_function(I[b])
            test = LogisticRegression(C=0.1, class_weight='balanced').fit(I, dtr.y).decision_function(T)
        folds.append(dict(tr=f0['tr'], te=f0['te'], inner=inner, test=test, cfg=names))
    return dict(folds=folds)


def report_b(B, M):
    rows = []
    for n, r in B.items():
        rs = [v for k, v in r.items() if k.startswith('reshuffle')]
        rows.append({'Approach': n, 'Main 5-fold': M.loc[n, 'False alarms'], 'Reshuffles: average': np.mean(rs),
                     'Reshuffles: lowest': np.min(rs), 'Reshuffles: highest': np.max(rs),
                     'Leave one person out': r['leave one person out']})
    T = pd.DataFrame(rows).set_index('Approach')
    R = pd.DataFrame({n: [v for k, v in r.items() if k.startswith('reshuffle')] for n, r in B.items()})
    T['Average rank (1 = best)'] = R.rank(axis=1).mean()
    T['Top 3 finishes (of 10)'] = (R.rank(axis=1) <= 3).sum()
    if 'B4 Logistic regression' in R:
        T['Beat B4 (of 10)'] = (R.lt(R['B4 Logistic regression'], axis=0)).sum()
    return T.sort_values('Reshuffles: average')
