"""Regression and causal controls for privileged transfer and online replay."""
import numpy as np
import torch
import pytest
from torch.nn import functional as F
from src import direction_trial as dt, actor_teacher as teach, actor_student as st
from src import teacher_replay as replay, motion_check as mc, actor_monitor as online
from src.semantic_frames import ROOT
from src.interval_transfer import raw


def test_no_static_signal_or_future():
    x = torch.randn(35,16,dtype=torch.double)
    for h in (dt.changes,replay.relative):
        torch.testing.assert_close(h(x)[:14],h(x[:14]))
        torch.testing.assert_close(h(x+3.4),h(x))
        assert not h(x[:1].repeat(30,1)).abs().gt(1e-10).any()
    y = dt.changes(x[-10:].flip(0))
    torch.testing.assert_close(y[-1,-16:],-dt.changes(x)[-1,-16:])


def test_feature_break_resets_memory():
    c = torch.randn(10,3)
    v = torch.randn(5,9)
    z = dt.features(c,v,[0,1,2,7,8])
    assert not z[3:8,9:].any()
    with pytest.raises(ValueError):
        dt.features(c,v,[0,1,1,7,8])


def test_equal_area_and_teacher_direction():
    actor,control = teach.masks((18,30),[(-1,2,6,6),(24,10,20,10)])
    assert np.count_nonzero(actor)==np.count_nonzero(control)==78
    assert not np.array_equal(actor,control)
    x = torch.randn(5,3,512)
    torch.testing.assert_close(st.direction(x),st.direction(torch.cat([x,x])))
    torch.testing.assert_close(st.direction(x).flip(0),st.direction(x[:,[0,2,1]]))


def test_refuse_leakage_and_duplicate():
    with pytest.raises(ValueError):
        st.predict({},['seen'],dict(train=['seen']))
    with pytest.raises(ValueError):
        dt.partitions(dict(folds=[[['a'],[],['a'],[]]],fit_extra=[],dev_extra=[],extra=[],controls=[[]]),0)


def test_cooldown_and_later_hit():
    row = dict(source='example',fold=0,contact_s=12.,start_s=0.,end_s=12.,frame_interval_s=.04)
    a = replay.replay_row(row,[[1.,5.,10.],[1.,4.,10.]],lambda t:t!=1.)
    assert a['warnings']==[4.,10.] and a['hit']
    assert a['warnings'][0] < 9.


def test_streaming_prefix_and_cut():
    m = dict(vision=st.sp.HASHES['vision'],
             heads=dict(contrast=dict(axis=torch.randn(512,dtype=torch.double),level=.6)),
             refs=dict(positive=torch.randn(5,512,dtype=torch.double),negative=torch.randn(4,512,dtype=torch.double)))
    x = torch.randn(28,512,dtype=torch.double)
    monitor = online.Monitor(m)
    rows = [monitor.update(.4*i,v) for i,v in enumerate(x)]
    assert [r['score'] for r in rows]==pytest.approx(st.project(x,m['heads']['contrast']['axis'],True))
    q = replay.relative(F.normalize(x))
    ref = mc.u.context_score(q,m['refs']['positive'],m['refs']['negative'])
    assert [r['motion_margin'] for r in rows]==pytest.approx(ref.tolist(),abs=1e-9)
    assert monitor.update(11.2,x[1],segment=1)['score']==.5
    assert monitor.update(14.,x[0],segment=1)['score']==.5


def test_streaming_all_sources():
    if not (mc.DEST/'results.json').exists():
        pytest.skip('Run motion study first')
    torch.set_num_threads(1)
    meta = {r['key']:r for r in raw.read(ROOT/'frames.json')}
    traces = raw.read(replay.DEST/'traces.json')
    rows = raw.read(mc.DEST/'results.json')['records']['contrast_centroid']
    assert len(rows)==len(set(r['source'] for r in rows))==53
    folds = [replay.restore(mc.DEST,'fold',i) for i in range(5)]
    for r in rows:
        k = r['source']
        state = folds[r['fold']]
        assert k not in state['refs']['train']+state['dev']+state['heads']['contrast']['used']
        monitor = online.Monitor(state)
        with np.load(ROOT/(k+'.npz'),allow_pickle=False) as a:
            data = torch.from_numpy(a['x'])
        decisions = [monitor.update(t,v) for t,v in zip(meta[k]['times'],data,strict=True)]
        assert [d['time_s'] for d in decisions if d['warning']]==r['warnings']
        assert [d['score'] for d in decisions]==pytest.approx(traces[k]['change'],abs=1e-10)


def test_static_filter_counterexample():
    if not (replay.DEST/'results.json').exists():
        pytest.skip('Run paired replay first')
    r = raw.read(replay.DEST/'results.json')
    replay.match(r['records']['union_still'],r['records']['union_context'])
    assert all(r['static_pass'][v['source']]==(v['contact_s'] is not None)
               for v in r['records']['union_all'])
    assert r['summary']['union_all']['false_alarms']>0
    assert r['summary']['union_context']['pre_window_alarms']>0


def test_proxy_separation_and_recount():
    p = ROOT/'transfer/results.json'
    if not p.exists():
        pytest.skip('Run UT transfer first')
    report = raw.read(p)
    assert report['verified_first_contact_recall'] is None and report['primary_fold']==0
    assert set(report['records'])=={f'{m}_{i}' for m in ('V1','actor') for i in range(5)}
    for name,rows in report['records'].items():
        assert len(rows)==len(set(r['source'] for r in rows))==23
        assert all('contact_s' not in r and all(0<=t<r['end_s'] for t in r['warnings']) for r in rows)
        control = [r for r in rows if r['action_start_proxy_s'] is None]
        leads = [r['action_start_proxy_s']-r['warnings'][0] for r in rows if r not in control and r['warnings']]
        stats = report['activity_proxy_summary'][name]
        assert len(control)==3 and sum(r['end_s'] for r in control)==pytest.approx(121.8)
        assert sum(len(r['warnings']) for r in control)==stats['false_alarms']
        assert sum(1<=t<=3 for t in leads)==stats['timely']
        assert 20-len(leads)==stats['silent']


def test_timing_audit():
    from src.actor_evidence import outcome,paired
    row = dict(contact_s=5.,warnings=[3.96])
    assert outcome(row)=='timely' and outcome(row,.1)=='late'
    assert outcome(dict(contact_s=10.,warnings=[1.,8.]))=='early'
    assert paired({'a','b','c'},{'d'})['descriptive_p']==.625


def test_raw_demo_equivalence():
    p = ROOT/'raw_010.json'
    if not p.exists():
        pytest.skip('Run raw replay first')
    demo = raw.read(p)
    reference = raw.read(mc.DEST/'results.json')['records']['contrast_centroid']
    r = next(r for r in reference if r['source']=='pos_010_small')
    assert demo['fold']==r['fold']
    assert [t for t in demo['warnings'] if t<r['contact_s']]==r['warnings']
    assert demo['research_only'] and not demo['calibrated']
