import numpy as np
import pytest
from src import local_contrast_flow as lf,local_contrast_confirm as rule

BOX=np.array([[46,32,82,98,.91]])
WH=(256,144)
ZERO=np.zeros_like(lf.fc.POINTS)
V=np.random.default_rng(967).normal(size=ZERO.shape)


def test_no_detection_no_decision():
    state=lf.State()
    assert state.step(0,0,ZERO,True,BOX,WH) is None
    assert state.step(.4,0,V,True,BOX[:0],WH) is None


def test_past_only_and_copies():
    state=lf.State()
    frame=V.copy()
    state.step(0,0,frame,True,BOX,WH)
    frame[:]=0
    first=state.step(.4,0,ZERO,True,BOX,WH)
    before=first['relative'].copy()
    assert np.linalg.norm(before)>0
    state.step(.8,0,V*1000,True,BOX,WH)
    np.testing.assert_array_equal(first['relative'],before)


@pytest.mark.parametrize('scene,t,valid',[(1,.4,True),(0,.7,True),(0,.4,False)])
def test_reset(scene,t,valid):
    state=lf.State()
    state.step(0,0,V,True,BOX,WH)
    assert state.step(t,scene,ZERO,valid,BOX,WH) is None
    if not valid:
        assert state.step(.8,scene,V,True,BOX,WH) is None


def test_translation_removed():
    state=lf.State()
    state.step(0,0,V,True,BOX,WH)
    x=state.step(.4,0,V*2,True,BOX,WH)
    state=lf.State()
    state.step(0,0,V+[50,-15],True,BOX,WH)
    y=state.step(.4,0,V*2+[-2,8],True,BOX,WH)
    for m in lf.MODES:
        np.testing.assert_allclose(x[m],y[m],atol=1e-10)


def test_matching_field_rejects_spurious_contrast():
    tiled=np.tile(V[:,:16],(1,2,1))
    state=lf.State()
    state.step(0,0,ZERO,True,BOX,WH)
    x=state.step(.4,0,tiled,True,BOX,WH)
    assert np.linalg.norm(x['person'])>0
    np.testing.assert_allclose(x['relative'],0)


def test_confirm_current_and_same_scene():
    signals=[(0,0,None,.6,.1),(.4,1,None,.6,.1),(.8,1,None,.6,.1)]
    assert rule.confirm([.4,.8],signals)==dict(confirmed=[.4,.8],sustained=[.8])
    with pytest.raises(ValueError):
        rule.confirm([.5],signals)


def test_reject_repeat_or_nonfinite():
    state=lf.State()
    state.step(0,0,ZERO,True,BOX,WH)
    with pytest.raises(ValueError):
        state.step(0,0,V,True,BOX,WH)
    with pytest.raises(ValueError):
        state.step(.4,0,V*np.nan,True,BOX,WH)
