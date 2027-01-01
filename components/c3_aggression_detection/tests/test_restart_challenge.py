import pytest
from src.restart_challenge import windows,evaluate,check


def test_exact_five_second_gap_and_overlap():
    assert windows([(1,100),(20,80),(150,200),(251,300)],10,310)==[
        dict(clear=20.1,contact=25.1)]


def test_first_only_ignores_previous_alert_and_future():
    assert evaluate([(1,2),(9,10),(14,14.5)],10,16)['status']=='stale'
    assert evaluate([(1,2),(11,11),(14,14.5)],10,16)['status']=='premature'
    assert evaluate([(1,2),(16,16.1)],10,16)['status']=='silent'


@pytest.mark.parametrize('wall,status',[(13,'timely'),(15,'timely'),(15.1,'late'),(12.9,'premature')])
def test_inclusive_window(wall,status):
    assert evaluate([(12,wall)],10,16)['status']==status


def test_deadline_and_clock():
    assert check([(0,.1,False),(.4,1.1,True)],1)==[(.4,1.1)]
    for items in [[],[(0,.1,False)],[(0,.1,False),(.4,.3,True),(.8,1.1,False)],
                  [(0,.5,True),(.4,.4,True),(.8,1.2,True)]]:
        with pytest.raises(ValueError):
            check(items,1)
    with pytest.raises(ValueError):
        evaluate([],2,5)
