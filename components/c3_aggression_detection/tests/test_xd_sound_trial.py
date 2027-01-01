import numpy as np
import pytest
from src import xd_sound_trial as st

aw=st.aw


def scores(value):
    return {k:value if k=='Shout' else 0 for k in aw.CUE_NAMES}


def test_audio_uses_past_only():
    x=np.arange(32000,dtype=float)
    ready=x/16000.
    assert aw.past(x,ready,.99) is None
    a=aw.past(x,ready,1.5)
    assert a[-1]==21999
    x[22000:]=np.nan
    np.testing.assert_equal(a,aw.past(x,ready,1.5))
    ready[21999]=1.51
    assert aw.past(x,ready,1.5) is None


def test_no_imputation_across_missing():
    x=np.ones(32000)
    x[3000]=np.nan
    assert aw.past(x,np.zeros_like(x),1.2) is None
    assert st.strength(None) is None


def test_background_and_sound_alone():
    assert st.strength(dict(scores(.81),Music=.82))==0
    row=dict(t=1.,support=True,actor=False,watch=False,ready=False,crowd=False)
    assert not any(st.corroborate([row],[dict(t=1.,scores=scores(.99))]).values())


def test_audio_rejects_unavailable_without_losing_base():
    row=dict(t=1.,support=True,actor=True,watch=False,ready=True,crowd=True)
    a=st.corroborate([row],[dict(t=1.,scores=None)])
    assert a['augmented']==[1.] and not a['sound_motion']
    with pytest.raises(ValueError):
        st.corroborate([row],[dict(t=1.01,scores=scores(.99))])


def test_decision_grid():
    assert [round(t*24) for t in st.clock(2.)]==[0,10,20,31,42]
    assert list(st.clock(10/24))==[0.]


def test_support_required():
    row=dict(t=2.,support=False,actor=True,watch=False,ready=False,crowd=False)
    audio=[dict(t=2.,scores=scores(.6))]
    assert not st.corroborate([row],audio)['sound_proposal']
    assert st.corroborate([dict(row,support=True)],audio)['sound_proposal']==[2.]
