import pytest
from src import shifted_recurrence as study


def trace(n):
    return [dict(t=.2+.4*j,motion=False,contrast=False) for j in range(n)]


def test_first_alarm_cannot_be_replaced():
    rows=trace(20)
    rows[0]['motion']=True
    rows[4]['contrast']=True
    rows[13]['contrast']=True
    rows[13]['motion']=True
    ticks=study.summarize(rows)
    assert ticks==pytest.approx([.2,5.4])
    assert study.cohort.classify(7,ticks[0])=='premature'


def test_gap_fails():
    for rows in ([],trace(5)[::2],trace(2)[::-1]):
        with pytest.raises(ValueError):
            study.summarize(rows)


def test_proposal_is_not_alert():
    rows=trace(20)
    rows[1].update(proposal=True,margin=-.1)
    rows[16].update(proposal=True,margin=.2,contrast=True)
    assert study.summarize(rows)==[rows[16]['t']]


@pytest.mark.parametrize('fps',[25,29,30])
def test_offset_is_causal(fps):
    times=study.check.clock(fps,10.)
    assert .2<=times[0]<.25
    for t in times:
        j=study.s.offset_id(round(t*fps),fps)
        assert 0<=j/fps<=t-.2+1e-9
        assert (j+1)/fps>t-.2


def test_agreement_uses_later_time():
    from src.half_tick_audit import agree
    assert agree([1,8,15],[1.2,7,16.1])==[1.2,8]
    assert agree([], [10])==[]


def test_delivery_penalty():
    from src.half_tick_audit import summarize
    rows=[dict(contact=5.,test=[3.9]),dict(contact=None,test=[.2],seconds=1800)]
    assert summarize(rows,'test',0.)['timely']==1
    q=summarize(rows,'test',.2)
    assert q['late']==1 and q['rate']==2.
