import pytest
from src import xd_fixed_pair as xd


def row(k,end,pos=False):
    return dict(key=k,digest=k,group=k,end=end,onset=end if pos else None)


def test_match_independent_order_and_clocks():
    src=[row('b',8),row('c',12,True),row('a',20),row('d',7,True)]
    plan=xd.match(src)
    assert plan==xd.match(src[::-1])
    assert [x['key'] for x in plan]==['c','a','d','b']
    assert [x['stop'] for x in plan]==[12,12,7,7]


def test_invalid_source_or_short_control():
    with pytest.raises(ValueError):
        xd.match([row('x',12),row('x',6,True)])
    with pytest.raises(ValueError):
        xd.match([row('x',5),row('y',6,True)])


def test_correct_first_and_placebo():
    a=dict(positive=True,pair=0,seconds=10,ticks=22,crowd=[1.,8.],ready=[],both=[1.,8.])
    b=dict(a,positive=False,crowd=[8.])
    result=xd.summary([a,b])[0]
    assert (result['timely'],result['premature'],result['placebo'],result['alarms'])==(0,1,1,1)
    with pytest.raises(ValueError):
        xd.summary([a,dict(b,ticks=21)])


def test_censoring():
    frames=[dict(t=i/24,frame=i,support=True,actor=False,watch=False,crowd=False,ready=False,eligible=True)
            for i in [0,10,21,31]]
    r=dict(key='a',pair=0,onset=1.25,stop=1.25)
    assert xd.evaluate(r,frames[:-1])['ticks']==3
    with pytest.raises(ValueError):
        xd.evaluate(r,frames)
    with pytest.raises(ValueError):
        xd.evaluate(r,frames[:2])
