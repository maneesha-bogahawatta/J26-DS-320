import pytest
from src.dance_challenge import union_mask,report


def test_concurrent_people_do_not_multiply_exposure():
    assert list(union_mask([(1,4),(2,5),(5,5)],7))==[0,1,1,1,1,1,0]


@pytest.mark.parametrize('interval',[(-1,0),(1,0),(3,3),(1,4)])
def test_bad_annotation_boundaries(interval):
    with pytest.raises(ValueError):
        union_mask([interval],3)


def test_one_past_end_does_not_extend_file():
    assert sum(union_mask([(1,3)],3))==2


def test_rates_weight_time():
    rows=[dict(key='a',seconds=60,annotated=20,warnings=2,inside=1),
          dict(key='b',seconds=180,annotated=100,warnings=0,inside=0)]
    s=report(rows)
    assert s['affected']==1 and s['recordings']==2
    assert s['rate']==30 and s['annotated_rate']==30
