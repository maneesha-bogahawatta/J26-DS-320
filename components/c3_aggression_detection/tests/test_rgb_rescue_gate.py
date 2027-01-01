from src.rgb_rescue_gate import gated
import pytest


def test_requires_earlier_forecast():
    clock=[(0,1),(.4,1),(.8,1)]
    assert gated(clock,[.4],[0,.4,.8],[])==[.8]
    assert gated(clock,[.4],[0,.4],[])==[]


def test_reset_and_expiry():
    assert gated([(0,1),(.4,2)],[0],[.4],[])==[]
    assert gated([(0,1),(.6,1)],[0],[.6],[])==[]
    assert gated([(i/2,1) for i in range(22)],[0],[10.5],[])==[]
    with pytest.raises(ValueError):
        gated([(0,1),(0,1)],[],[],[])


def test_first_warning_kept():
    assert gated([(0,1),(.4,1),(.8,1)],[.4],[.8],[0])==[0]
