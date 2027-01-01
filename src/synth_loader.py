"""synth_loader.py: loads our synthetic PROSPIE files (versions 2 and 3) in the same layout as netsu_core.

Version 3 has the 155 measured PROSPIE sessions unchanged, plus a synthetic continuation of each one
to 8 hours. Version 2 has 12 fully synthetic 8-hour sessions, each built on one PROSPIE person's body data.
Our group built both on top of PROSPIE (Loughborough University, CC BY-NC 4.0).

Every row keeps its original person in `origin_pid`, so we can always split by the original person.
The file enforces three things. Synthetic rows are never test data, test labels come from measured rows
only, and synthetic training rows are only used for people outside the test fold.
"""
import numpy as np
import pandas as pd

# Same names and order as netsu_core.COLUMNS (copied so this file does not need scikit-learn).
COLUMNS = ['cond','time','event','pid','sex','age','mass','height','bodyfat','vo2peak','acclim','trained','clothing',
 'env_rh','env_t','wind','tfront','rhfront','tback','rhback','workrest','vo2','speed','grade','solar','sol1','sol2','sol3',
 'sweatL','core','dcore','sk_abdomen','sk_calf','sk_chest','sk_foot','sk_hand','sk_head','sk_lowerarm','sk_lowerback',
 'sk_thigh','sk_upperarm','sk_upperback','ins_skin','tamb_neck','br','hr','hrtype','TS','TC','TP','SW','RPE',
 'rr_m','sdrr_m','rmssd_m','rr_s','sdrr_s','rmssd_s']

# v2 synthetic id -> the PROSPIE person whose body data it copies (same condition). We found that for each v2
# session exactly one PROSPIE person in its condition has identical sex, age, mass, height, body fat, VO2peak,
# acclimation and training status. Person 44 is the template for two sessions (conditions 10 and 11).
V2_TEMPLATE = {1001: 1, 1002: 5, 1003: 10, 1004: 31, 1005: 48, 1006: 45, 1007: 36, 1008: 44, 1009: 44,
               1010: 11, 1011: 4, 1012: 38}

V3_ROWS, V3_REAL_ROWS, V3_SESSIONS, V3_PEOPLE = 74555, 17264, 155, 40
SYNTHETIC_LABEL_STATUS = ('synthetic_target', 'real_input_synthetic_future_target')


def _to_bench(df):
    """First 58 columns (PROSPIE layout) -> netsu_core names, numbers, 9999 -> missing (as netsu_core.load_prospie)."""
    if df.shape[1] < 58:
        raise ValueError('expected the 58 PROSPIE columns first')
    x = df.iloc[:, :58].copy()
    x.columns = COLUMNS
    for c in COLUMNS:
        if c != 'time':
            x[c] = pd.to_numeric(x[c], errors='coerce')
    return x.replace(9999, np.nan).drop(columns='time')


def load_v3(path, check=True):
    """Real PROSPIE rows plus the synthetic 8-hour continuations, one row per minute, bench layout.
    Added columns: tmin (minute), trial ('<pid>_c<cond>', as netsu_core), is_synthetic (0/1), origin_pid,
    origin_trial, source_excel_row (PROSPIE Excel row for measured rows)."""
    raw = pd.read_csv(path, low_memory=False)
    need = {'trial_id', 'minute_index', 'data_origin', 'is_synthetic', 'source_excel_row'}
    if not need <= set(raw.columns):
        raise ValueError(f'not a v3 file: missing {sorted(need - set(raw.columns))}')
    if not ((raw.is_synthetic == 1) == (raw.data_origin == 'SYNTHETIC_EXTENSION')).all():
        raise ValueError('is_synthetic and data_origin disagree')
    x = _to_bench(raw)
    x['tmin'] = raw.minute_index.astype(float).values
    x['trial'] = x.pid.astype(int).astype(str) + '_c' + x.cond.astype(int).astype(str)
    if not (('P' + x.trial.str.replace('_c', '_C', regex=False)) == raw.trial_id).all():
        raise ValueError('trial_id does not match Participant and Condition')
    x['is_synthetic'] = raw.is_synthetic.astype(int).values
    x['origin_pid'] = x.pid.astype(int)
    x['origin_trial'] = x.trial
    x['source_excel_row'] = raw.source_excel_row.values
    x = x.sort_values(['trial', 'tmin']).reset_index(drop=True)
    if check:
        if len(x) != V3_ROWS or int((x.is_synthetic == 0).sum()) != V3_REAL_ROWS:
            raise ValueError(f'unexpected v3 size: {len(x)} rows, {int((x.is_synthetic == 0).sum())} real')
        if x.trial.nunique() != V3_SESSIONS or x.origin_pid.nunique() != V3_PEOPLE:
            raise ValueError('unexpected v3 sessions or people')
        first_syn = x[x.is_synthetic == 1].groupby('trial').tmin.min()
        last_real = x[x.is_synthetic == 0].groupby('trial').tmin.max()
        if not (first_syn == last_real.loc[first_syn.index] + 1).all():
            raise ValueError('a synthetic minute is not after the measured minutes of its session')
    return x


def load_v2(path, check=True):
    """the 12 synthetic 8-hour sessions, bench layout. pid stays the synthetic id (1001..1012) so the bench keeps
    sessions apart; origin_pid is the PROSPIE person whose body data the session copies (V2_TEMPLATE)."""
    raw = pd.read_csv(path, low_memory=False)
    x = _to_bench(raw)
    x['tmin'] = (pd.to_numeric(raw.Time) * 1440).round(6).values
    x['trial'] = 'v2_' + x.pid.astype(int).astype(str) + '_c' + x.cond.astype(int).astype(str)
    x['is_synthetic'] = 1
    unknown = set(x.pid.astype(int)) - set(V2_TEMPLATE)
    if unknown:
        raise ValueError(f'v2 ids without a known template person: {sorted(unknown)}')
    x['origin_pid'] = x.pid.astype(int).map(V2_TEMPLATE)
    x['origin_trial'] = x.origin_pid.astype(str) + '_c' + x.cond.astype(int).astype(str)
    x['source_excel_row'] = np.nan
    x = x.sort_values(['trial', 'tmin']).reset_index(drop=True)
    if check and (x.trial.nunique() != 12 or (x.groupby('trial').size() != 481).any()):
        raise ValueError('unexpected v2 layout (expected 12 sessions of 481 minutes)')
    return x


def attach_synth_labels(x, label_path):
    """Adds the synthetic file's 30-min label (synth_y) and label_status from the v3 label file. For reference only: the bench
    makes its own label (the event label counts heat-intolerance and 39.5 C stops; the synthetic file's label counts 38.5 C only)."""
    lab = pd.read_csv(label_path)
    lab['trial'] = lab.trial_id.str[1:].str.replace('_C', '_c', regex=False)
    lab['tmin'] = lab.minute_index.astype(float)
    lab = lab.rename(columns={'future_38_5_within_30min': 'synth_y'})[['trial', 'tmin', 'synth_y', 'label_status']]
    out = x.merge(lab, on=['trial', 'tmin'], how='left', validate='one_to_one')
    return out


def real_only(x):
    """Measured PROSPIE rows only."""
    return x[x.is_synthetic == 0].copy()


def assert_real_test(x):
    """Raise if a test set holds anything synthetic: synthetic rows, or labels that use synthetic minutes."""
    if (x.is_synthetic != 0).any():
        raise ValueError(f'test set holds {int((x.is_synthetic != 0).sum())} synthetic rows; synthetic data is never test data')
    if 'label_status' in x and x.label_status.isin(SYNTHETIC_LABEL_STATUS).any():
        raise ValueError('test set holds labels made from synthetic future minutes (real_input_synthetic_future_target)')
    return x


def test_rows(x, test_people, include_synthetic=False):
    """Measured rows of the test people. Asking for synthetic rows raises. Build the label from these rows only
    (netsu_bench.make_table on this frame), so no synthetic minute can reach a test label."""
    if include_synthetic:
        raise ValueError('synthetic rows are never test data')
    t = x[x.origin_pid.isin(np.asarray(test_people)) & (x.is_synthetic == 0)].copy()
    if 'label_status' in t:
        t = t.drop(columns=['synth_y', 'label_status'])      # the synthetic file's labels may use synthetic minutes; never test labels
    return assert_real_test(t)


def train_rows(x, test_people):
    """Every row (measured and synthetic) whose original person is outside the test fold."""
    return x[~x.origin_pid.isin(np.asarray(test_people))].copy()


def assert_person_split(train, test):
    """Raise if an original person appears on both sides."""
    both = set(train.origin_pid) & set(test.origin_pid)
    if both:
        raise ValueError(f'original people on both sides of the split: {sorted(both)}')
