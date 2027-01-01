import pytest
from src.rgb_phase_trial import Trigger, fit, issue
from src.rgb_cross_support import Arbiter,combine


def test_conjunction_and_reset():
    tr=Trigger([.1,.1])
    assert tr.step(0,.8,-.1)['instant']==0
    assert tr.step(.4,.6,.4)['persistent']==0
    assert tr.step(.8,.8,.4)['persistent']==pytest.approx(1.)
    assert tr.step(1.2,.5,0)['instant']==0
    assert tr.step(1.6,.8,.3)['persistent']==0
    assert tr.step(2.4,.8,.3)['persistent']==0
    with pytest.raises(ValueError):
        tr.step(2.4,.8,.3)


def test_calibration_excludes_training_extremes():
    normal=[dict(t=i*.4,appearance=.6,margin=.01) for i in range(4)]
    state=fit({'a':normal})
    assert issue(normal,state)=={'instant':[],'persistent':[]}
    out=issue(normal+[dict(t=1.6,appearance=.8,margin=.2),dict(t=2.,appearance=.8,margin=.2)],state)
    assert out==dict(instant=[1.6],persistent=[2.])


def test_no_single_side_or_backdating():
    arb=Arbiter()
    assert not arb.step(0,0,True,True)
    assert arb.step(.2,1,False,True)
    assert not arb.step(.4,0,True,True)
    assert not arb.step(5.,0,True,True)
    assert arb.step(5.2,1,False,True)


def test_stale_evidence_and_invalid_clock():
    arb=Arbiter()
    assert not arb.step(.1,1,False,True)
    assert not arb.step(.4,0,True,False)
    with pytest.raises(ValueError):
        arb.step(.4,1,True,True)


def test_only_emits_when_evidence_arrives():
    state=dict(scales=[1.,1.],levels={'instant':1.})
    rows=[[dict(t=t,appearance=.6,margin=.1)] for t in (0.,.2)]
    assert combine(rows,[[0.],[]],state)==dict(positive=[.2],high=[])
    assert combine(rows,[[],[]],state)==dict(positive=[],high=[])
    with pytest.raises(ValueError):
        combine(rows,[[.1],[]],state)
