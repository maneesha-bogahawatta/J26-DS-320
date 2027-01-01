import torch
from src import caption_bridge as cb,caption_trial as trial,change_residual as cr


def test_order_and_future():
    v=dict(duration=30,timestamps=[[5,6],[1,3],[2,5.1],[8,10]],
           sentences=['A man punches another man','Two people are standing together',
                      'A third person walks towards them','Several people run away'])
    r,=cb.candidates('Fighting001',v)
    assert r['index']==1 and r['end']<r['boundary'] and r['status']=='provisional_caption_proxy'
    v['sentences'][-1]='Police arrive at the scene'
    assert cb.candidates('Fighting001',v)==[r]
    assert not cb.candidates('Normal_Videos001',v)


def test_language_filter():
    v=dict(duration=8,timestamps=[[2,4],[5,6]],sentences=['A man carrying a gun','A man hits someone'])
    assert not cb.candidates('Assault001',v)
    v['sentences'][0]='A person stands outside the house'
    assert not cb.candidates('Shooting001',v)
    v['timestamps'][0]=[0,1]
    assert not cb.candidates('Assault001',v)


def test_train():
    p=torch.eye(4,dtype=torch.double)
    n=-p
    w=cb.learn(p,n)
    assert torch.all(w>0) and torch.isclose(w.norm(),w.new_tensor(1.))


def test_prefix_only():
    x=torch.randn(15,5)
    a=torch.eye(5,dtype=torch.double)
    def score(x):
        return trial.scores(cr.series(x,[0]*len(x),torch.arange(len(x))*.4),a)
    z=score(x)
    assert torch.isneginf(z[:4]).all() and torch.isfinite(z[4:]).all()
    assert torch.allclose(z[:9],score(x[:9]))
