from pathlib import Path
import numpy as np
import pytest

from src import interaction_views as view, interaction_rank as rank
from src import interaction_replay as rp, interaction_examples as ex
from src import interaction_monitor as mon, interaction_adapt as adapt
from src.foundation_io import sha256


def boxes():
    return np.array([[5.,1.,19.,29.,.6],[22.,2.,36.,29.,.9],[3.,1.,4.,2.,.9]])


def test_phase_and_exclusion():
    e=[dict(start=100,end=140),dict(start=165,end=215)]
    m=view.schedule(e,25)
    assert 120 in m and all(r['phase']=='active' for r in m[120])
    for n,rows in m.items():
        for r in rows:
            if r['phase']=='pre':
                assert n<r['start'] and not any(a['start']<=n<=a['end'] for a in e)


def test_person_selection_does_not_change_input():
    b=boxes()
    original=b.copy()
    assert len(view.people(b))==2
    assert len(view.people(b,[0,0,20,30]))==1
    assert not view.people(b,[55,55,65,65])
    np.testing.assert_array_equal(b,original)


def test_crop_intervention():
    frame=np.random.default_rng(42).integers(0,255,(40,60,3),dtype=np.uint8)
    a,b=view.crop_pair(frame,view.people(boxes()))
    assert a.shape==b.shape==(224,224,3)
    assert not np.array_equal(a,b)
    np.testing.assert_array_equal(a[:10],b[:10])


def test_causal_selection_resets_on_cuts_and_gaps():
    times=np.array([0.,.4,.8,1.6])
    off=[0,1,1,2,2]
    b=boxes()
    assert rp.pick(.4,times,[0,0,0,0],off,b)[0]==0
    assert rp.pick(.4,times,[0,1,1,1],off,b) is None
    assert rp.pick(1.6,times,[0]*4,off,b) is None
    with pytest.raises(ValueError):
        rp.pick(.3,times,[0]*4,off,b)


def test_pairs_cancel_recording_offsets_and_exclude_unopposed_groups():
    x=np.array([[1.,0.],[0.,0.],[0.,2.],[0.,0.],[18.,91.]])
    y=np.array([1,0,1,0,0])
    ids=np.array(['a','a','b','b','c'])
    original=rank.fit(x,y,ids)
    x[:2]+=100
    x[2:4]-=63
    changed=rank.fit(x,y,ids)
    np.testing.assert_allclose(original['beta'],changed['beta'])
    assert original['sources']==['a','b']


def test_rank_ties_equal_source_weight():
    s=rank.rank(np.array([1.,1.,1.,2.,1.]),np.array([1,0,0,1,0]),np.array(list('aaabb')))
    assert s['mean']==.75 and s['n']==2


def test_proposal_training_keeps_observation_inside_interval():
    times=np.arange(18)*.4
    chosen=ex.choose(times,np.zeros(18),np.arange(19),np.tile(boxes()[0],(18,1)),7.)
    assert {y for y,_ in chosen.values()}=={0,1}
    for i,(y,_) in chosen.items():
        gap=7.-times[i]
        assert (1.2<=gap<=3) if y else gap>3


def test_monitor_cooldown_and_reset():
    def fake(frame,b):
        return np.array([[1.,0],[0.,1.]])
    model=dict(mode='detail',mean=[0],scale=[1],rms=1.,guard=0.,beta=[1.,0.])
    m=mon.Monitor(fake,{'active_original':dict(beta=[1.,0.],level=0.)},model)
    frame=np.zeros((40,50,3))
    b=boxes()
    assert not m.update(0.,0,frame,b,False)['warning']
    assert m.update(.4,0,frame,b[:0],True)['warning']
    assert not m.update(.8,0,frame,b,True)['warning']
    assert m.update(1.2,1,frame,b[:0],True)['margin'] is None
    assert m.update(5.5,1,frame,b,True)['warning']
    with pytest.raises(ValueError):
        m.update(5.5,1,frame,b,True)
    m.reset()
    assert m.update(0.,0,frame,b,True)['warning']


@pytest.mark.skipif(not (adapt.ROOT/'results.json').exists(),reason='Local CPU outputs unavailable')
def test_no_fold_overlap_or_unpaired_evaluation():
    plan=rank.read(ex.ROOT/'inputs.json')['plan']
    receipt=rank.read(adapt.ROOT/'frozen.json')
    for i in range(5):
        p=adapt.ROOT/f'fold{i}.json'
        assert sha256(p)==receipt[p.name]
        model=rank.read(p)
        fit,dev,test=rp.trial.base.dt.partitions(plan,i)
        assert model['fit']==fit and not set(fit)&set(dev+test)
        for head in model['models'].values():
            assert set(head['sources']+head['normal'])<=set(fit)
    assert all(all(k.startswith('seq') for k in m['sources']) for m in rp.frozen().values())


@pytest.mark.skipif(not (adapt.ROOT/'results.json').exists(),reason='Local CPU outputs unavailable')
def test_first_warning_and_controls_recount():
    d=rank.read(adapt.ROOT/'results.json')
    base=rank.read(rp.ROOT/'results.json')
    prop={r['source']:r['warnings'] for r in base['records']['rise']}
    for s in d['summary']:
        rr=d['records'][s['method']]
        assert len(rr)==len({r['source'] for r in rr})==82
        assert all(set(r['warnings'])<=set(prop[r['source']]) for r in rr)
        fight=[r for r in rr if r['contact_s'] is not None]
        assert len(fight)==26
        leads=[r['contact_s']-r['warnings'][0] for r in fight if r['warnings']]
        assert sum(1<=x<=3 for x in leads)==s['timely']
        assert sum(x>3 for x in leads)==s['premature']
        for cohort,key,rate in ((True,'extra','extra_per_hour'),(False,'main','per_hour')):
            controls=[r for r in rr if r['contact_s'] is None and (r['source'] in base['extra'])==cohort]
            assert len(controls)==(29 if cohort else 27)
            count=sum(len(r['warnings']) for r in controls)
            seconds=sum(r['end_s']-r['start_s'] for r in controls)
            assert count==s[key] and count*3600/seconds==pytest.approx(s[rate])
