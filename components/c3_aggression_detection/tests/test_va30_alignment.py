import pytest
from src.va30_alignment import overlap
from src.va30_player import classify,ut


def test_intersection():
    assert overlap(10,9)==overlap(9,10)==(7,8)
    assert overlap(10,8) is None
    assert overlap(10,11.5)==(8.5,9)
    assert overlap(10,4) is None


def test_missing_timing():
    for x in [float('nan'),float('inf'),-1]:
        with pytest.raises(ValueError):
            overlap(3,x)


def test_first_alarm_limits():
    assert [classify(x) for x in (None,-1,.99,1,3,3.01)]==[
        'silent','late','late','timely','timely','premature']


def test_prefix_no_onset():
    for end in [3.067,8.933,11.3,42.5,216.,236.7]:
        ticks=ut.ticks(30,end)
        assert ticks[0]==0 and ticks[-1]<end<=ticks[-1]+.40001
