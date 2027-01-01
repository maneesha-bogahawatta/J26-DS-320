import numpy as np
import pytest
from src import solo_pose as s,solo_supervision as sup,solo_contrast as sc


def person(x):
    row=np.zeros(56)
    row[:5]=[x,0,x+20,100,.9]
    row[5::3]=x+np.arange(17)
    row[6::3]=np.arange(17)*5
    row[7::3]=.8
    return row


def test_single_visible():
    f=lambda t,i,c:dict(t=t,segment=c,boxes={i:person(2)})
    values=list(s.observe([f(0,1,0),f(.4,1,0),f(.8,2,0),f(1.2,2,1),f(2.5,2,1)]))
    assert [bool(v) for _,v in values]==[False,True,False,False,False]
    a=person(0)
    a[7::3]=0
    assert s.descriptor(a,person(0),.4) is None


def test_prefix_and_mirror():
    a,b=person(12),person(20)
    x=s.descriptor(a,b,.4)
    for r in (a,b):
        r[[0,2]]=100-r[[2,0]]
        r[5::3]=100-r[5::3]
    np.testing.assert_allclose(x,s.descriptor(a,b,.4))
    with pytest.raises(ValueError):
        s.descriptor(a,b,0)


def test_roles():
    event=dict(start=10,end=30,side=1,box=[0,0,100,100])
    def frame(t,a,b):
        return dict(t=t,pairs={(1,2):None},boxes={1:person(a),2:person(b)})
    seq=[frame(1,1,70)]
    assert sup.main_id(seq,event,(1,2),10)==2
    assert sup.main_id(seq,dict(event,side=None),(1,2),10) is None
    assert sup.main_id(seq+[frame(1.4,70,1)],event,(1,2),10) is None


def test_no_cross_event():
    rows=[dict(j=1,uid='a',kind='main',x=np.array([1.,2.])),
          dict(j=1,uid='b',kind='partner',x=np.array([0.,np.nan]))]
    assert sc.contrasts(rows,np.ones(2))==[]
    rows[1]['uid']='a'
    np.testing.assert_equal(sc.contrasts(rows,np.ones(2)),[[1.,0.]])


def test_two_observations_same_person():
    model=dict(head=dict(mean=[0.],scale=[1.],beta=[1.,0.]),mean=[0.])
    x=np.ones(1)
    trace=s.score_stream([(0,{1:x}),(.4,{2:x}),(.8,{2:x}),(1.2,{})],model)
    assert [z['solo'][1] for t,z in trace]==[None,None,2,None]
