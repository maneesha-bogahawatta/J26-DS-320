import math
import numpy as np
import pytest
from src import phase_control_gate as g, phase_union_audit as a


@pytest.mark.parametrize('fps',[25,30])
def test_frame_grid(fps):
    r=dict(fps=fps,start=20.,seconds=1.4)
    grid=list(g.pc.indices(r))
    assert [i for i,decision in grid if decision]==[round(t*fps) for t in (20.2,20.6,21.)]
    assert all(20<=i/fps<21.4 for i,_ in grid)


def test_equivalent_history():
    rng=np.random.default_rng(4)
    trace=[dict(t=i*.4,cut=i//45,actor=False,watch=(i in (14,36,70)),appearance=.7,margin=.1) for i in range(100)]
    boxes={i:rng.uniform(size=(rng.integers(1,4),56)) for i in range(100)}
    subset={i:boxes[i] for i in g.needed(trace)}
    assert len(subset)<100
    expected=g.primary(trace,boxes,{})
    assert expected and g.primary(trace,subset,{})==expected


def test_joint_alarm_and_cooldown():
    assert a.merge([1,7,12],[.8,6,7,12])==[.8,6,12]
    assert a.merge([],[])==[]
    with pytest.raises(ValueError):
        a.merge([float('nan')],[])


def test_null_and_pairing():
    assert a.rate_upper(0,2)==pytest.approx(-math.log(.05)/2)
    assert a.paired([True]*6+[False],[False]*6+[True])['nominal_sign_p']==.125
    assert a.paired([True],[True])['nominal_sign_p']==1
