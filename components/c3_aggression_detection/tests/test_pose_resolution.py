import numpy as np
import pytest
from src import pose_resolution_review as review
from src.pose_window_opportunity import eligible


def test_first_alarm_budget():
    assert eligible(7,.2,10,[])
    assert not eligible(7,.2,10,[6])
    assert not eligible(7,.2,10,[7.1])
    assert not eligible(9,.2,10,[])
    with pytest.raises(ValueError):
        eligible(7,-.2,10,[])


def test_clock():
    r={'times':np.arange(20)*.4,'end':8.}
    sl=review.pilot.target_slice(r)
    assert sl.start==8 and sl.stop==18
    with pytest.raises(ValueError):
        review.pilot.target_slice(dict(r,end=7.6))


def test_two_distinct_people():
    x=np.zeros(56)
    x[:5]=[1,1,11,31,.9]
    y=x.copy()
    y[[0,2]]+=20
    boxes={1:x,2:y}
    labels={1:np.array([1,1,10,30]),2:np.array([21,1,10,30])}
    f=dict(boxes=boxes,pairs={(1,2):(None,1)})
    v=review.inspect(f,labels,(1,2))
    assert v['selected'] and v['linked'] and not v['upper']
    for z in boxes.values():
        z[7::3]=.5
    assert review.inspect(f,labels,None)['upper']
    assert not review.inspect(f,{1:labels[1]},None)['detected']
    assert not review.inspect(f,dict.fromkeys([1,2],labels[1]),None)['detected']


def test_track_break():
    x=np.zeros(56)
    x[:5]=[1,1,11,31,.9]
    z=dict(observed=np.array([x,x]),idx=[0,1],offsets=np.array([0,1,2]))
    a,b=review.frames(z,slice(None),[0,.4],[0,1])
    assert not set(a['boxes'])&set(b['boxes'])
