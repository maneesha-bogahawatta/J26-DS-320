import pytest
from src import omission_trial as trial


def test_two_thirds():
    assert trial.accept([True,False,True])
    assert not trial.accept([True,False])
    assert not trial.accept([True]*11+[False]*6)
    assert trial.accept([True]*12+[False]*5)
    with pytest.raises(ValueError):
        trial.accept([])


def test_prefix_and_reset(monkeypatch):
    class Fake:
        def __init__(self,model,state):
            pass
        def step(self,t,x,s):
            if t>.4:
                raise ValueError('Future input')
            return dict(actor_warning=x,alarm=False)
    monkeypatch.setattr(trial.c.cp.bm,'Monitor',Fake)
    def result(scene):
        return trial.votes([True,False,True],[0,.4,.8],[0,scene,scene],[(None,None)],[.4])
    assert result(0)=={.4:[True]}
    assert result(1)=={.4:[False]}
