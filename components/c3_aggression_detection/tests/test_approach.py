import numpy as np
import pytest
import torch
from torch.nn import functional as F

from src import approach_geometry as g, approach_forecast as trial
from src.approach_replay import Stream


def observation(*x):
    rows = np.zeros((len(x),56))
    for row,mid in zip(rows,x):
        row[:5] = [mid-15.,10.,mid+15.,110.,.95]
    return rows


def fields(x):
    return dict(zip(g.COLUMNS,x))


def test_crossing():
    assert g.entering(np.array([2.42,0.]),np.array([-1.,0.]))==pytest.approx(2.)
    assert g.entering(np.array([0.,0.]),np.array([2.,1.]))==0.
    for v in ([1.,0.],[0.,0.],[-1.,.8]):
        assert np.isinf(g.entering(np.array([2.,0.]),np.array(v)))


def test_pair_motion_direction_and_scale():
    geom = g.Geometry()
    reverse = g.Geometry()
    for i in range(4):
        approaching = observation(50.+i*10,250.-i*10)
        v = fields(geom.step(i*.4,1,approaching))
        other = fields(reverse.step(i*.4,1,approaching[::-1]))
        assert v==pytest.approx(other)
    assert v['ttc']>.7 and v['interaction']>0
    geom = g.Geometry()
    for i in range(4):
        v = fields(geom.step(i*.4,0,observation(80.-10*i,220.+10*i)))
    assert v['ttc']==v['approach']==0 and v['linked_pair']==1


def test_observation_gaps_and_cuts():
    a = g.Geometry()
    a.step(0,0,observation(50.,160.))
    assert fields(a.step(.4,0,observation(60.,150.)))['linked_pair']
    assert not fields(a.step(.8,1,observation(70.,140.)))['linked_pair']
    assert not fields(a.step(2.,1,observation(80.,130.)))['linked_pair']
    assert not a.step(2.4,1,observation()).any()
    assert not fields(a.step(2.8,1,observation(90.,120.)))['continued']
    with pytest.raises(ValueError):
        a.step(2.8,1,observation())


def test_ambiguous_assignment_is_abstention():
    assert not g.association(g.people(observation(50.,70.)),g.people(observation(60.)))
    assert not g.association(g.people(observation(60.)),g.people(observation(50.,70.)))
    assert not g.association(g.people(observation(60.)),g.people(observation(260.)))


@pytest.mark.parametrize('mode',trial.MODES)
def test_stream_matches_vectorized_prefix(mode):
    rng = torch.Generator().manual_seed(127)
    codes = torch.randn(37,512,dtype=torch.double,generator=rng)
    axes = torch.randn(3,512,dtype=torch.double,generator=rng)
    x = [observation(50.+i,180.-i) for i in range(37)]
    c = dict(records=[dict(t_s=.4*i,segment_id=int(i>15)) for i in range(len(x))])
    geom = g.Geometry()
    z = torch.tensor(np.stack([geom.step(r['t_s'],r['segment_id'],o) for r,o in zip(c['records'],x)]))
    s = torch.cat([trial.innovations(F.normalize(codes[sl]),axes) for sl in trial.across_segments(c)])
    bank = trial.combine(s,z,mode)
    w = torch.randn(bank.shape[1],dtype=torch.double,generator=rng)
    stream = Stream(dict(beta=w,bias=0.,centre=torch.zeros_like(w),axes=axes,level=.5,mode=mode))
    rows = [stream.update(r['t_s'],r['segment_id'],d,v) for r,d,v in zip(c['records'],x,codes)]
    assert [r['score'] for r in rows]==pytest.approx((bank@w).sigmoid().tolist(),abs=1e-10)
    assert not rows[16]['candidate'] and not rows[17]['candidate']


def test_static_image_and_clock():
    x = torch.ones(32,512,dtype=torch.double)
    axes = x[:3]
    assert trial.innovations(x,axes).abs().max()<1e-10
    c = dict(records=[dict(t_s=v,segment_id=0) for v in [0,.4,1.5,1.9]])
    assert trial.across_segments(c)==[slice(0,2),slice(2,4)]


def test_development_calibration_resets():
    contexts = [dict(video_id=k,start=0.,end=4.,records=[dict(t_s=.4*i,segment_id=int(i>=5)) for i in range(10)])
                for k in ['event','control']]
    labels = {k:dict(contact_s=t,kind='test',frame_interval_s=.04) for k,t in [('event',4.),('control',None)]}
    level,stats = trial.calibrate((contexts,labels),[[.1,.1,.9,.9,.9,.5,.5,.5,.5,.5],[.15]*10])
    assert stats['timely']==1 and stats['false_alarms']==0 and level>.15


def test_area_change_has_no_static_or_future_lookahead():
    from src.approach_support import rise,salience
    t = np.arange(8)*.4
    assert salience(observation(50.,150.,250.),200)==pytest.approx(.95)
    assert not rise([.2]*8,t,[0]*8).any()
    a = rise([.1,.1,.1,.3,.4,.7,.7,.7],t,[0]*5+[1]*3)
    assert a[3]==pytest.approx(.2)
    assert not a[5:].any()
    np.testing.assert_allclose(a[:4],rise([.1,.1,.1,.3],t[:4],[0]*4))


def test_cannot_accept_proposal_before_detection():
    from src.approach_support import apply
    row = dict(source='test',fold=0,start_s=0.,end_s=6.,contact_s=6.,
               frame_interval_s=.04,warnings=[2.])
    with pytest.raises(ValueError):
        apply(row,np.array([.5,2.1]),np.array([.2,.2]),.1)


def test_no_duplicates_for_box_coverage():
    from src.approach_visibility import matches
    gt = {1:np.array([35.,10.,30.,100.]),2:np.array([37.,10.,30.,100.])}
    assert matches(gt,observation(50.))==(True,False)
    assert matches(gt,observation(50.,52.))==(True,True)
    assert matches(gt,observation())==(False,False)


def test_frozen_experiment():
    if not (trial.OUT/'results.json').exists():
        pytest.skip('Run full CPU study first')
    plan = trial.raw.read(trial.OUT/'protocol.json')
    manifest = trial.raw.read(trial.OUT/'frozen.json')
    study = trial.raw.read(trial.OUT/'results.json')
    assert len(manifest)==15
    for name,digest in manifest.items():
        assert trial.sha256(trial.OUT/name)==digest
    for name,rows in study['records'].items():
        assert len(rows)==len(set(r['source'] for r in rows))==53
        ctrl = [r for r in rows if r['contact_s'] is None]
        assert len(ctrl)==27 and sum(r['end_s']-r['start_s'] for r in ctrl)==pytest.approx(2697.0533333)
        for r in rows:
            fit,dev,held = trial.dt.partitions(plan['folds'],r['fold'])
            assert r['source'] in held and r['source'] not in fit+dev
        if name!='V1':
            external = study['transfer'][name]
            assert len(external['records'])==23 and external['verified_contact_recall'] is None
            assert all('contact_s' not in r for r in external['records'])


def test_online_rise_reset_and_no_static_approval():
    from src.approach_dual import Evidence
    g = Evidence(torch.ones(2,4))
    for i in range(10):
        assert not g.step(.4*i,0,.4,torch.ones(4),True)
    assert 'rise' in g.step(4.,0,.7,torch.ones(4),True)
    assert not g.step(4.4,1,.9,torch.ones(4),True)


def test_agreement_without_future_frames():
    from src.approach_dual import OUT
    from src.approach_support import OUT as SUPPORT
    from src.teacher_replay import match, replay_row
    if not (OUT/'results.json').exists():
        pytest.skip('Run supplemental checks')
    a=trial.raw.read(SUPPORT/'results.json')['records']
    left={r['source']:r for r in a['V1_any']}
    independent=[replay_row(r,[r['warnings'],left[r['source']]['warnings']],lambda t:True)
                 for r in a['actor_any']]
    report=trial.raw.read(OUT/'results.json')
    match(independent,report['records']['rise'])
    assert report['summary']['rise']['control_seconds']==pytest.approx(2697.05333333)
    for k,rows in report['proxy_rows'].items():
        assert len({r['source'] for r in rows})==23
        assert all('action_start_proxy_s' in r and 'contact_s' not in r for r in rows)


def test_all_decision_replay_and_raw_prefix():
    audit = trial.OUT/'audit.json'
    if not audit.exists():
        pytest.skip('Run paired audit')
    data = trial.raw.read(audit)
    assert data['reference']==trial.sha256(trial.OUT/'results.json')
    for name in trial.MODES:
        assert data['verified'][name]['maximum']<1e-9
        assert data['verified'][name]['decisions']==10803
    demo=trial.raw.read(trial.inputs.OUT/'raw_010.json')
    cases=trial.raw.read(trial.OUT/'results.json')['records']['joint']
    row=next(r for r in cases if r['source']=='pos_010_small')
    assert demo['fold']==row['fold']
    assert row['warnings']==[t for t in demo['warnings'] if t<row['contact_s']]


def test_extra_exposure_and_alignment():
    folder=trial.inputs.OUT/'extra'
    if not (folder/'results.json').exists():
        pytest.skip('Run separate validation exposure')
    report=trial.raw.read(folder/'results.json')
    rows=report['records']
    orig=trial.raw.read(trial.OUT/'results.json')['records']['V1']
    assert len({r['source'] for r in rows})==len(rows)==29
    assert not {r['source'] for r in rows}&{r['source'] for r in orig}
    for k,s in report['summary'].items():
        assert sum(r['end']-r['start'] for r in rows)==pytest.approx(s['seconds'])
        assert sum(len(r[k]) for r in rows)==s['count']
        assert all(r['start']<=t<r['end'] for r in rows for t in r[k])
    assert all(set(r['rise'])<=set(r['V1']+r['actor']) for r in rows)
