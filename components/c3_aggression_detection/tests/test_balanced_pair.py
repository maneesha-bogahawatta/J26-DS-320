import numpy as np
import pytest
from src import balanced_pair as bp


def bank():
    return {k:dict(rows=[dict(x=np.full(30,i*.1),kind=name) for i,name in enumerate(bp.KINDS)])
            for k in ('first','second')}


def test_equal_mass_by_class_and_source():
    data=bank()
    data['first']['rows'].extend([data['first']['rows'][-1]]*150)
    model=bp.Density(data)
    assert np.allclose(model.weights.sum(0),1)
    assert np.allclose(model.weights[:-4].sum(0),.5)
    assert model.score(np.zeros(30))['balanced']>model.score(np.zeros(30))['empirical']


def test_insufficient_physical_recordings():
    data=bank()
    data['second']['rows'].pop(0)
    with pytest.raises(ValueError):
        bp.Density(data)


def frame(t,seg=0,pair=(1,2),n=1):
    return dict(t=t,segment=seg,pairs={pair:(np.zeros(30),n)})


@pytest.mark.parametrize('next_frame',[frame(.4,1),frame(.4,pair=(1,3)),frame(.8),frame(.4,n=0)])
def test_no_cross_identity_or_gap(next_frame):
    tr=bp.stream([frame(0),next_frame],bp.Density(bank()))
    assert tr[-1][1]['balanced']==(0.,None)


def test_causal_confirmation():
    data=[frame(0),frame(.4),frame(.8)]
    model=bp.Density(bank())
    tr=bp.stream(data,model)
    assert tr[:2]==bp.stream(data[:2],model)
    assert tr[0][1]['balanced'][1] is None
    assert tr[1][1]['balanced'][1]==(1,2)


def test_no_pose_input():
    x=np.zeros(30)
    model=bp.Density(bank())
    first=model.score(x)
    x[7:16]=1
    x[29]=1
    assert first==model.score(x)
