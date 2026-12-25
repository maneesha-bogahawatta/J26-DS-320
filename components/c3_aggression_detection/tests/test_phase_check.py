import pytest
from src import phase_check as p


def test_actual_video_frames():
    assert p.clock(25,1.4)==[.2,.6,1.]
    assert p.clock(29,1.4)==[6/29,18/29,31/29]


def test_incomplete_replay_rejected():
    c=p.clock(25,1.4)
    trace=[dict(t=t,warning=False) for t in c]
    assert p.verify(c,trace) is None
    with pytest.raises(ValueError):
        p.verify(c,trace[:-1])
    trace[1]['warning']=True
    assert p.verify(c,trace[:2])==.6
    with pytest.raises(ValueError):
        p.verify(c,trace)
