import numpy as np
import pytest
from src import dyad_features as df,dyad_model as dm,dyad_trial as study
from src import dyad_supervision as sup,dyad_confirm as cf,dyad_motion as motion
from src import dyad_diagnosis as diagnosis
from src.foundation_io import read_csv


def pair(dx=0.):
    b=np.zeros((2,56),dtype=float)
    b[0,:5]=[10+dx,10,40+dx,110,.9]
    b[1,:5]=[165-dx,15,195-dx,110,.95]
    return b


def model():
    def head():
        return dict(mean=np.zeros(len(df.NAMES)),scale=np.ones(len(df.NAMES)),beta=np.zeros(len(df.NAMES)+1))
    result={name:head() for name in ('engage','physical','direct','static')}
    result['engage']['beta'][df.NAMES.index('closing')]=2.
    return result


def test_pair_symmetric_and_closing():
    q=pair(10)
    a,b=df.geo.people(q)
    c,d=df.geo.people(pair())
    x=df.features(a,b,q[0],q[1],[(.4,c,d)])
    y=df.features(b,a,q[1],q[0],[(.4,d,c)])
    assert len(x)==len(df.NAMES)
    np.testing.assert_allclose(x,y)
    assert x[df.NAMES.index('closing')]>0
    assert x[df.NAMES.index('separating')]==0


def test_resets_and_no_gap_filling():
    tr=df.Tracker()
    tr.step(0.,0,pair())
    assert tr.step(.4,0,pair())['pairs'][1,2][1]==1
    tr.step(.8,0,pair()[:1])
    assert (1,2) not in tr.step(1.2,0,pair())['pairs']
    assert list(tr.step(1.6,1,pair())['pairs'].values())[0][1]==0
    assert list(tr.step(2.6,1,pair())['pairs'].values())[0][1]==0
    with pytest.raises(ValueError):
        tr.step(2.6,1,pair())


def test_future_detections_do_not_affect_history():
    def scores(last):
        tr=df.Tracker()
        return dm.trace([tr.step(t,0,b) for t,b in [(0.,pair()),(.4,pair(5)),(.8,last)]],model())
    assert scores(pair(10))[:2]==scores(pair()[:0])[:2]


def test_correspondence_only_within_activity_rectangle():
    tr=df.Tracker()
    f=tr.step(0.,0,pair())
    assert sup.assign(f,np.array([0.,0.,200.,120.]))[1]==(1,2)
    assert sup.assign(f,np.array([0.,0.,50.,120.])) is None


def test_targets_cannot_claim_lost_identity():
    tr=df.Tracker()
    frames=[tr.step(j*.4,0,pair() if j!=8 else pair()[:0]) for j in range(20)]
    acts=[dict(uid='event',action=4,start=40,end=50,box=[0.,0.,200.,120.])]
    rows,links=sup.targets(frames,acts,10.)
    assert links and all(r['kind']!='physical' for r in rows)
    tr=df.Tracker()
    rows,_=sup.targets([tr.step(j*.4,0,pair()) for j in range(20)],acts,10.)
    hits=[r for r in rows if r['kind']=='physical']
    assert hits and all(1<=4.-r['j']*.4<=3 for r in hits)


def test_no_cross_pair_score_carry():
    z=np.zeros(len(df.NAMES))
    s=dm.Scorer(model())
    for key,expected in [((1,2),.125),((1,2),.25),((1,3),.125)]:
        assert s.update(dict(pairs={key:(z,1)}))['two_stage']==(expected,key)


def test_stationary_control_zero_and_closing_positive():
    tr=df.Tracker()
    seq=[tr.step(j*.4,0,pair(dx)) for j,dx in enumerate([0,0,0,10])]
    vals=motion.trace(seq,model())
    assert vals[2][1]['increment'][0]==0.
    assert vals[3][1]['increment'][0]>0.
    z=seq[1]['pairs'][1,2][0]
    assert motion.counterfactual(model(),z)==dm.estimates(model(),z)['two_stage']


def test_opportunity_cooldown_and_gap():
    m=cf.Confirmation()
    for t in (0.,.4,.8):
        assert not m.step(t,0,0.,0.,False,False)[0]
    assert 'either' in m.step(1.2,0,.4,.1,True,False)[0]
    assert 'either' not in m.step(1.6,0,.4,.5,True,False)[0]
    assert not m.step(7.,0,.4,.8,True,False)[0]


def test_discrimination_is_per_source_and_requires_both_actions():
    samples={'a':[('physical',1),('social',1)],'b':[('physical',2),('social',1),('social',0)],
             'c':[('physical',3)]}
    r=diagnosis.compare(samples,'physical','social')
    assert r['mean']==.75 and r['n']==2


@pytest.mark.skipif(not (diagnosis.OUT/'diagnoses.json').exists(),reason='Local streams unavailable')
def test_v1_entry_same_decisions_and_full_exposure():
    dr=diagnosis.dr
    data,extra=dr.rp.streams()
    report=study.read(diagnosis.OUT/'diagnoses.json')['alarms']
    rows=report['records']['v1_entry']
    assert len(rows)==len({r['source'] for r in rows})==82
    n=0
    secs=0.
    for row in rows:
        k=row['source']
        assert set(row['warnings'])<=set(data[k]['V1'])
        if row['contact_s'] is None:
            n+=len(row['warnings'])
            secs+=row['end_s']-row['start_s']
    assert secs==pytest.approx(3761.0533333)
    s=report['stats']['v1_entry']
    assert s['false_alarms']+s['extra']==n
    assert sum(bool(r['warnings']) and r['contact_s'] is not None and
               1<=r['contact_s']-r['warnings'][0]<=3 for r in rows)==s['timely']


def test_calibration_uses_only_dev_and_excludes_control_peak():
    def make(x):
        return [(i*.4,{'m':(v,(1,2))}) for i,v in enumerate(x)]
    bank=dict(neg=make([.1,.6]),fight=make([.55,.9]),secret=make([1.,1.]))
    labels=dict(neg=None,fight=2.,secret=None)
    level=dm.calibrate(bank,'m',['fight','neg'],labels)
    assert level['timely']==1 and level['level']==.6
    assert not dm.emit(bank['neg'],'m',level['level'])


@pytest.mark.skipif(not (study.OUT/'summary.json').exists(),reason='Local UT data unavailable')
def test_cross_scene_recount():
    for scene in (0,1):
        m=study.read(study.OUT/f'scene{scene}.json')
        assert len(m['train'])==10 and all(int(k[3:])>10 if scene==0 else int(k[3:])<=10 for k in m['train'])
    r=read_csv(study.OUT/'competition.csv')
    s=study.read(study.OUT/'summary.json')['localization']
    for mode in ('largest','two_stage','static'):
        assert np.mean([np.mean([float(v[mode]) for v in r if v['source']==k])
                        for k in set(v['source'] for v in r)])==pytest.approx(s[mode]['mean'])


@pytest.mark.skipif(not (motion.OUT/'results.json').exists(),reason='Local evaluation data unavailable')
def test_recount_all_contact_arms():
    dr=motion.dr
    extra=set(dr.plan_sources()[2])
    for folder in (dr.ROOT,cf.OUT,motion.OUT):
        results=study.read(folder/'results.json')
        for s in results['summary']:
            rows=results['records'][s['method']]
            assert len(rows)==len({r['source'] for r in rows})==82
            pos=[r for r in rows if r['contact_s'] is not None]
            assert len(pos)==26
            leads=[r['contact_s']-r['warnings'][0] for r in pos if r['warnings']]
            assert sum(1<=v<=3 for v in leads)==s['timely']
            assert sum(v>3 for v in leads)==s['premature']
            for ext,name,rate in [(True,'extra','extra_per_hour'),(False,'main','per_hour')]:
                n=[r for r in rows if not r['contact_s'] and (r['source'] in extra)==ext]
                assert len(n)==(29 if ext else 27)
                count=sum(len(r['warnings']) for r in n)
                assert count==s[name] and count*3600/sum(r['end_s']-r['start_s'] for r in n)==pytest.approx(s[rate])
