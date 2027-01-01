import pytest
from src import ucf_fixed_transfer as study


def trace(n, hits):
    return [dict(t=i*.4,**{k:i in hits for k in study.METHODS}) for i in range(n)]


def test_first_only_and_all_controls():
    a=study.evaluate(dict(key='p',end=8,onset=8),trace(20,[1,15]))
    b=study.evaluate(dict(key='n',end=8,onset=None),trace(20,[1,15]))
    for r in study.summarize([a,b]):
        assert r['timely']==0 and r['premature']==1
        assert r['seconds']==8 and r['alarms']==2 and r['rate']==900


@pytest.mark.parametrize('i',[5,10])
def test_inclusive_lead(i):
    a=study.evaluate(dict(key='p',end=5,onset=5),trace(13,[i]))
    assert study.summarize([a])[0]['timely']==1


@pytest.mark.parametrize('remove',[0,4,9])
def test_missing_tick(remove):
    seq=trace(10,[])
    seq.pop(remove)
    with pytest.raises(ValueError,match='coverage'):
        study.evaluate(dict(key='n',end=4,onset=None),seq)


def test_boundary_not_available():
    with pytest.raises(ValueError,match='coverage'):
        study.evaluate(dict(key='p',end=4,onset=4),trace(11,[10]))
