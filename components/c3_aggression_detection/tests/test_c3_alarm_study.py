import numpy as np
import pytest
from src import research_alarm as demo,visual_support as vs,visibility_placebo as ref
from src import warning_attribution as att


def packet(*warnings):
    return dict(fold=0,first_only=True,pace=True,operational=False,decisions=5,warnings=warnings)


def test_no_warning_never_beeps(monkeypatch):
    monkeypatch.setattr(demo,'notify',lambda x:pytest.fail('unexpected sound'))
    assert demo.report(packet(),2,True)['status']=='no_warning'


def test_warning_uses_actual_delivery(monkeypatch):
    calls=[]
    monkeypatch.setattr(demo,'notify',lambda x:calls.append(x))
    r=demo.report(packet(dict(t=1.6,elapsed=1.82)),2,True)
    assert calls==[True] and r['console_s']==1.82 and r['frame_s']==1.6


@pytest.mark.parametrize('clock',[1.5,3.,float('nan')])
def test_invalid_clock(clock):
    with pytest.raises(ValueError):
        demo.report(packet(dict(t=1.6,elapsed=clock)),2,False)


def test_masks():
    m,p=vs.mask_for((100,200,3),[[0,1,30,88],[48,5,70,10]])
    assert np.count_nonzero(m)==np.count_nonzero(p)==100
    assert not np.any(m&p)
    a,b=att.masks([(120,0,40,10),(560,0,50,40)])
    assert np.count_nonzero(a)==np.count_nonzero(b)==200


def test_intervention_requires_both_comparisons():
    assert vs.decide([.5,.1,.4])
    assert not vs.decide([.5,.1,.1])
    assert not vs.decide([.1,.1,.5])


@pytest.mark.parametrize('clock,scene',[(.4,1),(.7,0)])
def test_no_stale_mask(clock,scene):
    im=np.zeros((64,64,3),np.uint8)
    seq=[(0,0,im,[[2,2,20,20]]),(clock,scene,im,[])]
    assert not vs.inspect(seq,None,None)['accept']


def test_null_mass():
    np.testing.assert_allclose(ref.distribution([.4,.5,0]),[.3,.5,.2,0])
    assert ref.probability([0.,1.,2.,3.,3.5],4.)==.6
    with pytest.raises(ValueError):
        ref.probability([],4.)


def test_support_does_not_cross_scenes():
    box=np.array([[0,0,4,8,.7]])
    seq=[(0,0,box,10),(.4,1,box,10),(.8,1,box,10),(1.2,1,box,10)]
    assert ref.opportunities(seq,1.2)=={0:(False,1),.4:(False,1),.8:(True,1)}
