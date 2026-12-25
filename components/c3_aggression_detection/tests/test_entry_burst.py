import numpy as np
from src.entry_burst import motion, decision, evidence


def test_unmeasured_motion_abstains():
    assert not decision([None]*40,True)
    assert not evidence([0]*32+[None]*5+[10]*3)
    assert not evidence([0]*7+[10]*8)
    flat = np.zeros((198,352),dtype=np.uint8)
    assert motion(flat,flat) is None


def test_no_single_frame_trigger():
    assert not decision([0]*39+[99],True)


def test_transition_needs_proposal_context():
    trace = [1]*32+[8]*8
    assert decision(trace,False)==['either_burst']
    assert 'transition_burst' in decision(trace,True)


def test_constant_activity_is_not_escalation():
    assert not decision([12]*40,True)


def test_dominant_translation():
    rng = np.random.default_rng(4)
    im = rng.integers(0,256,size=(198,352),dtype=np.uint8)
    assert motion(im,np.roll(im,2,axis=1))==0


def test_independent_local_translation():
    rng = np.random.default_rng(5)
    im = rng.integers(0,256,size=(198,352),dtype=np.uint8)
    new = im.copy()
    new[40:150,80:190] = im[40:150,76:186]
    assert motion(im,new)>3
