import json
import pytest
from src import alarm_replay as replay,ucf_fixed_audit as audit


def test_story_cannot_invent_delivery(tmp_path):
    (tmp_path/'alarm.json').write_text(json.dumps(dict(status='review',video_sha256='x',
        frame_s=1,console_s=1.1)))
    (tmp_path/'summary.json').write_text(json.dumps(dict(video='x',pace=True,operational=False,
        warnings=[dict(t=1,elapsed=2)],decisions=1)))
    (tmp_path/'timeline.csv').write_text('t,elapsed,warning\n1,2,True\n')
    with pytest.raises(ValueError,match='Inconsistent'):
        replay.evidence(tmp_path)


def ticks():
    return [dict(t=i/30,appearance=.7,margin=-.01,support=True,actor=False,watch=False,
        v1=True,plain=False,crowd=False,all=False) for i in range(0,120,12)]


def test_different_endpoints():
    item=dict(key='test',end=4,fps=30,onset=4)
    a=audit.audit(item,ticks())
    assert a['v1']==0 and a['window']==5 and a['appearance']==0
    item['onset']=None
    assert audit.audit(item,ticks())['v1']==10


def test_interior_drift():
    seq=ticks()
    seq[5]['t']+=1/30
    with pytest.raises(ValueError,match='timestamp'):
        audit.audit(dict(key='x',end=4,fps=30,onset=4),seq)


def test_bad_boolean():
    seq=ticks()
    seq[-1]['v1']='False'
    with pytest.raises(ValueError,match='flags'):
        audit.audit(dict(key='x',end=4,fps=30,onset=4),seq)
