import pytest
from src.v1_delivery_pair import observe,audit


def tick(t,elapsed,candidate=False):
    return dict(t=t,elapsed=elapsed,candidate=candidate)


def test_no_second_chance():
    seq=[tick(0,.1),tick(.4,.6,True),tick(.8,2.,True)]
    rows=observe(seq,4.)
    assert len(rows)==2
    assert audit(rows,4.,.4)['status']=='premature'
    with pytest.raises(ValueError):
        audit(seq,4.,.4)


def test_deadline_censors_unprocessed_proposal():
    rows=observe([tick(0,.1),tick(.4,4.1),tick(.8,4.5,True)],4.)
    assert len(rows)==2
    result=audit(rows,4.,1.6)
    assert result['status']=='no_precontact'
    assert result['frozen_frame_status']=='timely'


def test_frame_and_wall_clocks():
    assert audit([tick(0,.1),tick(.4,1.2,True)],4.,.4)['status']=='timely'
    assert audit([tick(0,.1),tick(.4,4.,True)],4.,.4)['status']=='no_precontact'


@pytest.mark.parametrize('seq',[
    [tick(0,.1),tick(.4,.2,True)],
    [tick(0,.1),tick(.8,1.2,True)],
    [tick(0,.1),tick(.4,1.2)],
    [tick(0,.1),tick(.4,4.1)],
    [tick(.4,.5,True)]])
def test_invalid_trace(seq):
    with pytest.raises(ValueError):
        audit(seq,4.,.4)


def test_decode_cut_short():
    with pytest.raises(ValueError):
        observe([tick(0,.1)],4.)
