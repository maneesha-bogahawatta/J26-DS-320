import numpy as np
from src import vsd_rank as v
from src import vsd_prefix as p


def test_future_samples_do_not_affect_earlier_predictions():
    x = np.random.default_rng(17).normal(size=(11,20))
    out = v.features(x)
    x[7:] *= -1
    np.testing.assert_array_equal(out[:4],v.features(x)[:4])


def test_timing_and_cooldown():
    assert v.classify(4,7)=='timely'
    assert v.classify(6,7)=='timely'
    assert v.classify(4,7.1)=='early'
    assert v.classify(7,7.1)=='late'
    assert v.classify(None,7)=='silent'
    assert v.alarms([1.]*22,.5)==[4,14,24]
    assert v.alarms([.5],.5)==[]


def test_contrast():
    x = np.arange(7)[:,None]
    # t=4..10, onset 11. Prior t=4..7, target t=8..10.
    np.testing.assert_allclose(v.contrast(x,11),[3.5])
    assert v.contrast(x[:1],5) is None


def test_group_holdout_and_calibration():
    rows,arrays = {},{}
    for g in range(1,5):
        for prefix in ['angry','noviolence']:
            group = f'{prefix}_{g:02}'
            for j in range(2 if prefix=='angry' else 1):
                k = group+str(j)
                rows[k] = dict(group=group,onset=12 if prefix=='angry' else None)
                arrays[k] = np.arange(8)[:,None].astype(float)
    w,t,groups = v.train(rows,arrays,0)
    assert 'angry_01' not in groups
    for k,r in rows.items():
        if v.fold(r['group'])==0:
            arrays[k] *= 1000
    w2,t2,_ = v.train(rows,arrays,0)
    np.testing.assert_array_equal(w,w2)
    assert t==t2


def test_pcm_length():
    assert p.sample(bytes(44100*4)).shape==(15600,)
