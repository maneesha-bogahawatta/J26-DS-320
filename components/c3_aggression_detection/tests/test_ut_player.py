import pytest
from src.ut_player_report import outcome,detail,trial


def test_boundaries():
    assert [outcome(5,t) for t in (None,1.99,2,4,4.01,5)]==[
        'silent','premature','timely','timely','late','after_start']


@pytest.mark.parametrize('fps',[25,30])
def test_before_only(fps):
    assert trial.ticks(fps,1.2)==[0,.4,.8]
    with pytest.raises(ValueError):
        trial.ticks(0,1)


def test_delivery_lag():
    r=dict(key='example',fps=30,end=3,onset=3)
    items=[dict(t=t,elapsed=t+2.2,branch='',score='',novel='False',margin='') for t in [0,.4,.8,1.2]]
    with pytest.raises(ValueError):
        detail(r,items,1.)
    items[-1]['branch']='motion'
    row=detail(r,items,1.)
    assert row['frame_outcome']=='timely' and row['delivery_outcome']=='after_start'
    with pytest.raises(ValueError):
        detail(r,items[1:],1.)
