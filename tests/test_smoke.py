"""
Quick checks that our code still gives the numbers we reported.

Run from the repo folder:   python -m pytest tests -v -s
Only fast settings: logistic regression (B4) on the main split, plus one tiny gradient-boosting fit.
The PROSPIE file is downloaded once (about 1 min), and netsu_core.load_prospie checks its MD5.
Set NETSU_DATA_DIR to keep the data file somewhere else (default: data/ in the repo folder, which git ignores).

  (a) old bench: B4 AUROC 0.860, false alarms 0.5625 (the reference numbers of netsu_core.py)
  (b) new bench table: 10,277 rows, 103 event and 52 non-event sessions, 17 inputs, no schedule inputs
  (c) new bench, main split, honest cutoff: B4 false alarms 60%, warned 15+ min 81% (1 point allowed)
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import netsu_core as nc     # noqa: E402  (old bench)
import netsu_bench as nb    # noqa: E402  (new bench)

DATA_DIR = os.environ.get('NETSU_DATA_DIR', os.path.join(HERE, '..', 'data'))
NO_SCHEDULE = 'No schedule (17)'


# Shared data (built once per test run)
@pytest.fixture(scope='session')
def df():
    os.makedirs(DATA_DIR, exist_ok=True)
    return nc.load_prospie(os.path.join(DATA_DIR, 'prospie_v3.xlsx'))   # measured values, one row per minute


@pytest.fixture(scope='session')
def old_table(df):
    return nc.make_table(df)                       # old bench: label = core reaches 38.5 C within 30 min


@pytest.fixture(scope='session')
def new_table(df):
    return nb.make_table(df, 'new', 'session')     # new bench: 38.5 C or stopped (event 2 or 3) within 30 min


@pytest.fixture(scope='session')
def main_split(old_table):
    return nb.person_splits(old_table, 0)['main']  # same 5 folds of people as every earlier notebook


# The code loads
def test_imports():
    import netsu_alerts_v2  # noqa: F401  (alert logic, Netsu_08)
    import sklearn, pandas, numpy, scipy, openpyxl
    print(f'\nPython {sys.version.split()[0]} | scikit-learn {sklearn.__version__} | pandas {pandas.__version__} | '
          f'numpy {numpy.__version__} | scipy {scipy.__version__} | openpyxl {openpyxl.__version__}')
    for name in ['load_cycling', 'external_test', 'core_sensor_check']:
        assert hasattr(nb, name), f'netsu_bench.py is missing {name} (old 2026-10-18 copy?)'


# (a) old bench
def test_a_old_bench_b4(old_table):
    r = nc.evaluate('B4 Logistic regression', nc.logreg(), nc.FULL, old_table)
    print(f"\n(a) old bench, B4: AUROC {r['AUROC']:.3f}, false alarms {r['False alarms']:.4f}, "
          f"warned 15+ min {r['Warned 15+ min']:.0%}, {len(old_table)} rows")
    assert round(r['AUROC'], 3) == 0.860
    assert abs(r['False alarms'] - 0.5625) < 1e-9


def test_a_new_code_matches_old_bench(df, old_table, main_split):
    """netsu_bench.evaluate on the old label and all 23 inputs must give the same answer as netsu_core."""
    ref = nc.evaluate('B4', nc.logreg(), nc.FULL, old_table)
    chk = nb.evaluate(nb.make_table(df, 'old', 'session'), nb.INPUT_SETS['All 23 (old)'], 'B4', main_split)['metrics']
    print(f"\n(a) same check in netsu_bench: AUROC {chk['AUROC']:.3f}, false alarms {chk['False alarms']:.4f}")
    assert abs(chk['AUROC'] - ref['AUROC']) < 1e-9
    assert abs(chk['False alarms'] - ref['False alarms']) < 1e-9


# (b) new bench table
def test_b_new_bench_table(new_table):
    crosses = new_table.groupby('trial').crosses.first().astype(bool)
    feats = nb.INPUT_SETS[NO_SCHEDULE]
    print(f'\n(b) new bench: {len(new_table)} rows, {int(crosses.sum())} event sessions, '
          f'{int((~crosses).sum())} without, {new_table.pid.nunique()} people, {len(feats)} inputs, '
          f'schedule inputs among them: {sorted(set(feats) & set(nb.SCHEDULE)) or "none"}')
    assert len(new_table) == 10277
    assert int(crosses.sum()) == 103 and int((~crosses).sum()) == 52
    assert new_table.pid.nunique() == 40
    assert len(feats) == 17 and len(set(feats)) == 17
    assert not set(feats) & set(nb.SCHEDULE)
    assert set(feats) <= set(new_table.columns)


# (c) new bench, B4, main split
def test_c_new_bench_b4_main_split(new_table, main_split):
    m = nb.evaluate(new_table, nb.INPUT_SETS[NO_SCHEDULE], 'B4', main_split)['metrics']
    print(f"\n(c) new bench, main split, honest cutoff, B4: false alarms {m['False alarms']:.1%} "
          f"(of {m['Sessions without event']}), warned 15+ min {m['Warned 15+ min']:.1%} (of {m['Event sessions']}), "
          f"AUROC {m['AUROC']:.3f}")
    assert abs(m['False alarms'] - 0.60) <= 0.01
    assert abs(m['Warned 15+ min'] - 0.81) <= 0.01


# Working model GBm: settings and a tiny fit
def test_gbm_settings_and_tiny_fit(new_table):
    feats = nb.INPUT_SETS[NO_SCHEDULE]
    m = nb.make_model('GBm', feats)
    p = m.get_params()
    assert (p['max_depth'], p['learning_rate'], p['max_iter'], p['class_weight']) == (5, 0.1, nb.ITERS, 'balanced')
    up = {f for f, v in p['monotonic_cst'].items() if v == 1}
    assert up == {'hr_f', 'hr_dbase', 'hr_m10', 'hr_m30', 'hr_m60', 'sk_lowerarm_f', 'wr_dbase',
                  'wr_m10', 'wr_m30', 'wr_m60', 'env_t_f', 'env_rh_f', 'solar_on'}   # levels only; slopes stay free
    m.set_params(max_iter=20).fit(new_table[feats], new_table.y)                    # tiny fit: seconds, not minutes
    X = new_table[feats].sample(500, random_state=nc.SEED)
    s0 = m.predict_proba(X)[:, 1]
    s1 = m.predict_proba(X.assign(hr_f=X.hr_f + 20))[:, 1]
    print(f'\nGBm: {len(up)} of {len(feats)} inputs held to "risk can only rise"; '
          f'raising heart rate by 20 bpm lowered no score: {bool(np.all(s1 >= s0 - 1e-12))}')
    assert np.all(s1 >= s0 - 1e-12)
