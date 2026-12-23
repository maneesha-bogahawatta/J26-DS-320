import torch
import pytest
from src import delivery_train as train, delivery_contrast as contrast


def test_center_crop_intersection():
    from src.delivery_crop_audit import fraction
    assert fraction(0,100)==0
    assert fraction(100,80)==.5
    assert fraction(450,100)==.5
    assert fraction(140,360)==1
    with pytest.raises(ValueError):
        fraction(60,0)


def test_delay_moves_window_and_boundaries():
    t=torch.tensor([0.,1.,2.,3.,4.],dtype=torch.double)
    before,target=train.masks(t,4.,[0.,.2])
    assert target.tolist()==[[False,True,True,True,False],[False,True,True,False,False]]
    assert before.tolist()==[[True,False,False,False,False]]*2


def test_crossing_probability():
    x=torch.tensor([-1.,0.,2.])
    y=torch.tensor([1.,0.,1.])
    p=train.first_probability(x,y)
    assert p[0].item()==pytest.approx(.462117,abs=1e-6)
    assert p[1:].tolist()==[0.,0.]


def test_barrier_stable_with_reversed_order():
    early=torch.tensor([[[True,False]],[[True,True]]])
    target=torch.tensor([[[False,True]],[[False,False]]])
    s=torch.tensor([[5.,-4.],[2.,-2.]],requires_grad=True)
    loss=train.crossing_loss(s,early,target,torch.tensor([False,True]))
    loss.backward()
    assert torch.isfinite(loss) and s.grad[0,0]>0 and s.grad[0,1]<0 and s.grad[1,0]>0


def test_prefix_invariance():
    g=torch.Generator().manual_seed(11)
    x=torch.randn(30,512,generator=g,dtype=torch.double)
    axes=torch.randn(11,512,generator=g,dtype=torch.double)
    for fn in (contrast.change,lambda a:train.features(a,axes)):
        assert torch.allclose(fn(x)[:15],fn(x[:15]),atol=1e-10)
        assert torch.isfinite(fn(torch.zeros_like(x))).all()


def test_alarm_cooldown():
    assert train.alarms([1.,2.,4.,7.],[.4,.6,.8,.9],.4)==[2.,7.]
    with pytest.raises(ValueError):
        train.alarms([1.,2.],[.8],.5)


def test_first_alarm_only():
    rows=[]
    for i in range(113):
        cohort='fight' if i<26 else 'main' if i<94 else 'actor_only'
        rows.append(dict(key=i,cohort=cohort,contact=10. if i<26 else None,seconds=20.,
                         V1=[2.,8.],veto=[],actor_veto=[],zero=[],delayed=[8.9]))
    metrics={(r['method'],r['delay']):r for r in train.summary(rows)}
    assert metrics['V1',0.]['hits']==0
    assert metrics['V1',0.]['alarms']==136
    assert metrics['delayed',0.]['hits']==26
    assert metrics['delayed',.2]['hits']==0
