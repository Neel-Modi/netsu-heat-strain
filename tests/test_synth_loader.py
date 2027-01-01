"""Tests for src/synth_loader.py. Run from the repo folder:  python -m pytest tests -v
The tests on the synthetic files skip when the files aren't found in data/.
Paths: env NETSU_DATA (folder holding synthetic_V3_time_series/ and synthetic_v2/, default data/) and PROSPIE_XLSX
(the figshare file, MD5 cdbdb079...; default data/prospie_v3.xlsx)."""
import os, sys
import numpy as np, pandas as pd, pytest
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import synth_loader as asl

DATA = os.environ.get('NETSU_DATA', os.path.join(HERE, '..', 'data'))
V3 = os.path.join(DATA, 'synthetic_V3_time_series', 'netsu_prospie_real_plus_extended_8h.csv')
V3L = os.path.join(DATA, 'synthetic_V3_time_series', 'netsu_prospie_extended_30min_labels.csv')
V2 = os.path.join(DATA, 'synthetic_v2', 'netsu_synthetic_prospie_8h.csv')
PX = os.environ.get('PROSPIE_XLSX', os.path.join(HERE, '..', 'data', 'prospie_v3.xlsx'))
need_v3 = pytest.mark.skipif(not os.path.exists(V3), reason='v3 file not found')
need_v2 = pytest.mark.skipif(not os.path.exists(V2), reason='v2 file not found')
need_px = pytest.mark.skipif(not os.path.exists(PX), reason='PROSPIE file not found')


def tiny():
    """Two people, one session each: 3 measured minutes then 2 synthetic minutes."""
    rows = []
    for pid in (1, 2):
        for m in range(5):
            rows.append(dict(origin_pid=pid, pid=pid, trial=f'{pid}_c1', tmin=float(m), is_synthetic=int(m >= 3)))
    return pd.DataFrame(rows)


def test_tiny_split_is_by_person_and_test_is_real():
    x = tiny(); te = asl.test_rows(x, [2]); tr = asl.train_rows(x, [2])
    assert set(te.origin_pid) == {2} and (te.is_synthetic == 0).all() and len(te) == 3
    assert set(tr.origin_pid) == {1} and len(tr) == 5            # training keeps its synthetic rows
    asl.assert_person_split(tr, te)


def test_tiny_guards_raise():
    x = tiny()
    with pytest.raises(ValueError):
        asl.test_rows(x, [2], include_synthetic=True)
    with pytest.raises(ValueError):
        asl.assert_real_test(x)                                    # holds synthetic rows
    y = x[x.is_synthetic == 0].assign(label_status='real_input_synthetic_future_target')
    with pytest.raises(ValueError):
        asl.assert_real_test(y)                                    # real inputs, synthetic-future label
    with pytest.raises(ValueError):
        asl.assert_person_split(x[x.origin_pid == 1], x)           # person 1 on both sides


@need_v3
def test_v3_counts_and_order():
    x = asl.load_v3(V3)
    assert len(x) == 74555 and int((x.is_synthetic == 0).sum()) == 17264 and int((x.is_synthetic == 1).sum()) == 57291
    assert x.trial.nunique() == 155 and x.origin_pid.nunique() == 40
    assert (x.groupby('trial').tmin.agg(['min', 'max', 'count']).values == [0, 480, 481]).all()
    assert x.loc[x.is_synthetic == 1, 'source_excel_row'].isna().all()


@need_v3
def test_v3_labels_guard():
    x = asl.attach_synth_labels(asl.load_v3(V3), V3L)
    assert int((x.label_status == 'real_input_synthetic_future_target').sum()) == 3422
    with pytest.raises(ValueError):
        asl.assert_real_test(x[x.is_synthetic == 0])               # real rows still carry synthetic-future labels
    te = asl.test_rows(x, [1, 2, 3])                                # dropping the synthetic file's labels makes it a clean test frame
    assert 'label_status' not in te and (te.is_synthetic == 0).all()


@need_v2
def test_v2_template_people():
    x = asl.load_v2(V2)
    assert x.trial.nunique() == 12 and (x.is_synthetic == 1).all()
    assert x.groupby('trial').origin_pid.nunique().eq(1).all()
    assert sorted(set(x.origin_pid)) == [1, 4, 5, 10, 11, 31, 36, 38, 44, 45, 48]
    with pytest.raises(ValueError):
        asl.test_rows(x, [1], include_synthetic=True)
    assert len(asl.test_rows(x, [1])) == 0                         # v2 never gives test rows


@need_v3
@need_v2
@need_px
def test_bench_fit():
    """netsu_bench.make_table builds the 17 inputs from both files; v3's measured rows give exactly the bench table
    made from the figshare PROSPIE file; v2 template people match PROSPIE body data in the same condition."""
    nc = pytest.importorskip('netsu_core'); nb = pytest.importorskip('netsu_bench')
    feats = nb.INPUT_SETS['No schedule (17)']
    ref = nb.make_table(nc.load_prospie(PX), 'new')
    v3 = asl.load_v3(V3)
    real = nb.make_table(asl.real_only(v3).drop(columns=['is_synthetic', 'origin_pid', 'origin_trial', 'source_excel_row']), 'new')
    assert len(real) == len(ref) == 10277
    for c in feats + ['y', 'tmin', 'pid', 'mins_to_cross']:
        assert np.allclose(real[c].astype(float), ref[c].astype(float), equal_nan=True, rtol=1e-12, atol=1e-12), c
    full = nb.make_table(v3, 'new'); v2 = nb.make_table(asl.load_v2(V2), 'new')
    assert set(feats) <= set(full.columns) and set(feats) <= set(v2.columns)
    assert len(full) == 22883 and len(v2) == 4525
    pros = nc.load_prospie(PX).groupby('trial').first()
    demo = ['sex', 'age', 'mass', 'height', 'bodyfat', 'vo2peak', 'acclim', 'trained']
    s2 = asl.load_v2(V2).groupby('trial').first()
    for _, r in s2.iterrows():
        p = pros[(pros.pid == r.origin_pid) & (pros.cond == r.cond)]
        assert len(p) == 1 and np.allclose(p[demo].values[0].astype(float), r[demo].values.astype(float))
