import numpy as np
import pytest
from src.entry_memory import Memory, common_boxes


def boxes(*xs):
    return np.asarray([[x,0,x+10,20,.9] for x in xs],dtype=float).reshape(-1,5)


def test_bipartite():
    assert common_boxes(boxes(3,0),boxes(0,7)) == 2
    assert common_boxes(boxes(3),boxes(0,7)) == 1
    assert common_boxes(boxes(),boxes(0)) == 0


def event(previous,current):
    gate = Memory()
    for i,b in enumerate([boxes(),boxes(),previous,current]):
        result = gate.step(.4*i,0,b,False,i==3)
    return result['fired']


def test_transient():
    fired = event(boxes(0),boxes())
    assert 'turnover' in fired and 'memory' not in fired


def test_stable():
    fired = event(boxes(0),boxes(1))
    assert 'turnover' not in fired and 'memory' in fired


def test_veto_revisit():
    gate = Memory()
    for i,b in enumerate([boxes(0),boxes(),boxes(),boxes(),boxes(0)]):
        result = gate.step(.4*i,0,b,True,False)
    assert result['fired'] == ['reference']


def test_cooldown_and_clock():
    gate = Memory()
    for i in range(4):
        result = gate.step(.4*i,0,boxes(1) if i==3 else boxes(),True,False)
    assert 'reference' in result['fired']
    assert gate.step(1.6,0,boxes(2),True,False)['fired'] == ['persistent','memory']
    with pytest.raises(ValueError):
        gate.step(1.6,0,boxes(2),True,False)


def test_scene():
    gate = Memory()
    for i in range(5):
        gate.step(.4*i,0,boxes(),True,False)
    assert gate.step(2.,1,boxes(0),True,False)=={}
