import pytest
from src import phase_player as p


def test_delayed_never_backdates():
    gate=p.Decision()
    assert not gate.step(1,0,True,False)
    assert not gate.step(1.4,0,False,False)
    assert gate.step(1.8,0,False,True)
    assert not gate.step(2.2,0,False,True)


def test_continuity():
    for t,s in [(1.4,1),(2.,0)]:
        g=p.Decision()
        assert not g.step(1,0,True,False)
        assert not g.step(t,s,False,True)
        with pytest.raises(ValueError):
            g.step(t,s,False,True)


def test_expiry():
    g=p.Decision()
    for n in range(15):
        assert not g.step(.4*n,0,n==0,n>=13)


def test_immediate_and_cooldown():
    g=p.Decision()
    assert g.step(0,0,True,True)
    assert not g.step(.4,0,True,True)


def test_only_past_frames():
    t=[i/29 for i in (0,12,24,36,48)]
    assert p.pc.schedule(t,t[3],29)==[6,18,30]
    assert p.pc.schedule(t,t[0],29)==[]
    assert not p.pc.support(dict(appearance=.5,margin=.1))
    assert not p.pc.support(dict(appearance=.9,margin=0))
