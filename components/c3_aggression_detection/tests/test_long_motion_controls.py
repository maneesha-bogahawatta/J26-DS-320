import math
import pytest
from src import long_control_audit as a


def test_negative_exposure_bound():
    assert a.upper(0,2)==pytest.approx(-math.log(.05)/2)
    assert a.upper(3,1)==pytest.approx(7.753657,abs=1e-5)
    with pytest.raises(ValueError):
        a.upper(0,0)


def test_intervals():
    rows=[dict(actor='False',watch='False') for _ in range(160)]
    rows[70]['actor']='True'
    rows[144]['watch']='True'
    pose,rgb=a.run.schedule(rows)
    assert pose==set(range(56,72))|set(range(130,146))
    assert rgb==set(range(20,85))|set(range(94,159))


def test_merged_alarm_and_validity():
    row=dict(actor='False',watch='False',pose='False',rgb='False',novel='True',
             motion='True',score='1.2',reverse='-1',static='0',contrast='False')
    rows=[dict(row,t=str(j*.4)) for j in range(16)]
    rows[2]['contrast']='True'
    q=a.tally(rows,rows,1.,6.4)
    assert q['events']==[0.,5.2]
    assert q['usable']==16
    with pytest.raises(ValueError,match='Threshold'):
        a.tally(rows,rows,1.2,6.4)
    with pytest.raises(ValueError,match='Malformed'):
        a.tally([dict(rows[0],reverse='nan')],rows[:1],1.,6.4)


def test_short_trace_fails():
    row=dict(actor='False',watch='False',motion='False',contrast='False',pose='False',rgb='False',t='0')
    with pytest.raises(ValueError,match='Exposure'):
        a.run.summarize([row],5.)
