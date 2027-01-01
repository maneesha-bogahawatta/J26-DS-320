import pytest
from src import common_controls as c


def test_prevent_overlap():
    r=dict(key='hold',digest='d')
    f=dict(train=['fit'],dev=['validation'],used=['fit'])
    models=[(dict(refs=dict(train=['fit']),dev=['validation']),f,None)]
    sources={'fit':dict(digest='a'),'validation':dict(digest='b')}
    c.prevent_overlap(r,models,sources,set())
    with pytest.raises(ValueError):
        c.prevent_overlap(r,models,sources,{'d'})
    for k in ('fit','validation'):
        with pytest.raises(ValueError):
            c.prevent_overlap(dict(key=k,digest='d'),models,sources,set())
        with pytest.raises(ValueError):
            c.prevent_overlap(r,models,{**sources,k:dict(digest='d')},set())


def test_offset_must_be_past(monkeypatch):
    class Fake:
        def __init__(self,a):
            pass
        def update(self,t,v,seg):
            return dict(smoothed=v,motion_margin=.1)
    monkeypatch.setattr(c.cp.vm.am,'Monitor',Fake)
    rows=[dict(t=t,scene=0,cut=0) for t in [0.,.4,.8]]
    assert c.delayed(rows,[.4],[(.2,0,.4),(.6,0,.6)],None)==[.8]
    with pytest.raises(ValueError):
        c.delayed(rows,[.4],[(.45,0,.4),(.6,0,.6)],None)
    with pytest.raises(ValueError):
        c.delayed(rows,[.4],[(.2,0,.6)],None)
