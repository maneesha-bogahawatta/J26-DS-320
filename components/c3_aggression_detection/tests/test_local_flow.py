import numpy as np
import pytest
import torch

from src import local_flow as lf, local_flow_trial as trial


def test_global_motion_removed_and_local_motion_preserved():
    rng=np.random.default_rng(19)
    q=rng.uniform(0,120,(90,2))
    matrix=np.array([[1.01,.05],[-.05,1.01]])
    p=q@matrix.T+[1.,-5.]
    p[60:]+=np.array([3.,1.])
    result=lf.subtract_camera(p,q,np.arange(len(q))<60)
    assert result is not None
    np.testing.assert_allclose(result[:60],0.,atol=1e-4)
    np.testing.assert_allclose(result[60:],np.tile([3.,1.],(30,1)),atol=1e-4)
    assert lf.subtract_camera(p,q,np.arange(len(q))<8) is None


def test_flow_support_required():
    frame=np.zeros(lf.SIZE[::-1],np.uint8)
    detection=np.array([[0.,0.,110.,120.,.95]])
    assert not lf.measure(frame,frame,detection,lf.SIZE,.10).any()
    assert not lf.measure(frame,frame,detection,lf.SIZE,.40).any()
    assert not lf.measure(frame,frame,detection[:0],lf.SIZE,.10).any()


def test_prefix_invariance_and_flat_history():
    x=torch.rand(30,10,dtype=torch.double)
    torch.testing.assert_close(trial.dynamics(x)[:19],trial.dynamics(x[:19]))
    static=torch.ones_like(x)*.4
    torch.testing.assert_close(trial.dynamics(static)[:,10:],torch.zeros_like(x))


def test_veto_has_no_lookahead_or_new_events():
    t=[0.,.4,.8,1.2]
    values=[.5,.8,.4,.9]
    assert trial.veto(t,values,[0]*4,[0.,.8])==[.8]
    assert trial.veto(t,values,[0,0,1,1],[.8])==[]
    assert trial.veto(t,values,[0]*4,[])==[]
    with pytest.raises(ValueError):
        trial.veto(t,values,[0]*4,[.5])


def test_conditional_rank():
    def item(t):
        c=dict(records=[dict(t_s=i) for i in range(6)])
        return (c,None,None,dict(contact_s=t))
    cache=dict(case=item(6.),control=item(None))
    signal=torch.tensor([[0.],[0.],[0.],[1.],[1.],[0.]],dtype=torch.double)
    bank=dict(case=signal,control=torch.zeros_like(signal))
    model=trial.fit_head(list(cache),cache,bank)
    assert model['beta'][0]>0.
    with pytest.raises(ValueError):
        trial.base.it.score(cache,bank,['case'],model)


def test_full_recount():
    path=trial.ROOT/'results.json'
    if not path.exists():
        pytest.skip('Run optical flow study')
    report=trial.RAW.read(path)
    assert report['verified_transfer_contact'] is None
    plan=trial.RAW.read(trial.ROOT/'protocol.json')['plan']
    parent={r['source']:r for r in report['records']['rise']}
    for name,rr in report['records'].items():
        assert len({r['source'] for r in rr})==len(rr)==53
        hits=controls=0
        for row in rr:
            k=row['source']
            fit,dev,held=trial.base.dt.partitions(plan,row['fold'])
            assert k not in fit+dev and k in held
            if name.endswith('_veto'):
                assert set(row['warnings'])<=set(parent[k]['warnings'])
            if row['contact_s'] is not None:
                hits+=int(bool(row['warnings']) and 1<=row['contact_s']-row['warnings'][0]<=3)
            else:
                controls+=len(row['warnings'])
        assert hits==report['summary'][name]['timely']
        assert controls==report['summary'][name]['false_alarms']
    for name,rr in report['additional'].items():
        assert len(set(r['source'] for r in rr))==len(rr)==29
        assert sum(r['end_s']-r['start_s'] for r in rr)==pytest.approx(1064.)
        assert all(r['source'] not in parent for r in rr)
        assert sum(len(r['warnings']) for r in rr)==report['extra_stats'][name]['count']
    for rr in report['transfer'].values():
        assert len({r['source'] for r in rr})==len(rr)==23
        assert all('contact_s' not in r and 'action_start_proxy_s' in r for r in rr)


def test_visibility_concordance():
    from src.local_flow_audit import ordering
    lead=np.array([5.,4.,3.,2.,1.,.9])
    score=np.array([0.,.8,.8,.8,.8,1.])
    visible=np.array([False,True,True,True,True,True])
    r=ordering(score,lead,visible)
    assert r['all_pairs']==.75 and r['supported_pairs']==.5
    assert r['target']==3 and r['early']==2
    assert ordering(score,lead,np.zeros_like(visible))['supported_pairs'] is None


def test_human_region_residual_is_local(monkeypatch):
    rng=np.random.default_rng(4)
    past=rng.uniform(1,170,(190,2))
    now=past+[2.,1.]
    moving=(now[:,0]>60)&(now[:,0]<100)&(now[:,1]>30)&(now[:,1]<110)
    now[moving]+=[4.,0.]
    monkeypatch.setattr(lf,'points',lambda a,b:(now,past))
    v=lf.measure(None,None,np.array([[55.,20.,110.,120.,.9]]),lf.SIZE,.1)
    assert v[0]>0. and v[1]>.35
    monkeypatch.setattr(lf,'points',lambda a,b:(past+[2.,1.],past))
    v=lf.measure(None,None,np.array([[55.,20.,110.,120.,.9]]),lf.SIZE,.1)
    assert v[0]>0. and v[1]<1e-5


def test_matched_model_no_imputation():
    from src import local_flow_matched as m
    values=torch.tensor([1.,1.,-1.])
    ok=torch.tensor([False,True,True])
    assert m.accept([0.,1.,2.],[0.,1.,2.],values,ok,'abstain')==[1.]
    assert m.accept([0.,1.,2.],[0.,1.,2.],values,ok,'bypass')==[0.,1.]


def test_matched_training_excludes_unsupported_sources():
    from src import local_flow_matched as m
    c=dict(records=[dict(t_s=i) for i in range(6)])
    cache={k:(c,None,None,dict(contact_s=6. if k<5 else None)) for k in range(6)}
    x=torch.zeros(6,20,dtype=torch.double)
    x[:,0]=1.
    x[3:5,1]=1.
    x[3:5,2]=-1.
    bank={k:x.clone() for k in cache}
    bank[3][:,0]=0.
    bank[4][:3,0]=0.
    m1=m.learn(list(cache),cache,bank,True)
    assert m1['train']==[0,1,2] and torch.all(m1['beta']>=0)
    bank[4]*=17.
    m2=m.learn(list(cache),cache,bank,True)
    torch.testing.assert_close(m1['beta'],m2['beta'])


def test_matched_real_data():
    from src import local_flow_matched as m
    p=m.OUT/'results.json'
    if not p.exists():
        pytest.skip('Run matched study')
    r=trial.RAW.read(p)
    base=trial.RAW.read(trial.ROOT/'results.json')
    parent={v['source']:v for v in base['records']['rise']}
    for name,rows in r['records'].items():
        assert len({x['source'] for x in rows})==len(rows)==53
        assert all(set(x['warnings'])<=set(parent[x['source']]['warnings']) for x in rows)
        assert sum(t<x['contact_s']-3 for x in rows if x['contact_s'] is not None
                   for t in x['warnings'])==r['stats'][name]['pre_window_alarms']
        assert len(r['additional'][name])==29 and len(r['proxy'][name])==23
