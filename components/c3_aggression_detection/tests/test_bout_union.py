import pytest
from src.bout_union import timer,union
from src.veto_monitor import run


def test_timer_waits_for_real_tick():
    ticks=[(i*.4,0) for i in range(9)]
    assert timer(ticks[:-1],[0])==[]
    assert timer(ticks,[0])==[3.2]


@pytest.mark.parametrize("next_tick",[(.6,0),(.4,1)])
def test_timer_disarms_on_gap_or_cut(next_tick):
    assert timer([(0,0),next_tick],[0],delay=.3)==[]


def test_timer_clock():
    with pytest.raises(ValueError,match='Timestamp'):
        timer([(1,0),(1,0)],[])


def test_first_event_preserved_across_branches():
    assert union([8,12,18],[4,8,13])==[4,12,18]
    assert union([2,7],[2,7])==[2,7]


def test_fast_watch_rejects_v1(tmp_path):
    with pytest.raises(ValueError,match='actor-only'):
        run(None,tmp_path,1,1,fast_watch=True)


def test_delivery_rejects_later_hit(tmp_path):
    import json
    from src.bout_delivery import audit
    meta=dict(actor_only=True,fast_watch=True,ahead=True,playback_paced=True,
              first_only=True,fold=1,decisions=2,warnings=[dict(t=4,elapsed=4.5)])
    (tmp_path/'summary.json').write_text(json.dumps(meta))
    (tmp_path/'timeline.csv').write_text('t,elapsed,warning\n0,0.1,False\n4,4.5,True\n')
    ref=dict(fold=1,fast_watch=[4],contact=5.4)
    assert not audit(tmp_path,ref)['hit']
    ref['contact']=5.5
    assert audit(tmp_path,ref)['hit']
    ref['fast_watch']=[1,4]
    with pytest.raises(ValueError,match='First warning'):
        audit(tmp_path,ref)
