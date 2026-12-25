import json
import pytest
from src.fast_controls import audit


def sample(path):
    plan=dict(actor='a',forecast='f',script='s',watch='w')
    rec=dict(video_id='sample',duration=1.6,content_sha256='v')
    summary=dict(video='v',fast_watch=True,actor_only=True,fold=0,playback_paced=False,
                 actor_checkpoint='a',forecast_checkpoint='f',script='s',watch_script='w',
                 warnings=[{'t':.8}],decisions=4)
    (path/'summary.json').write_text(json.dumps(summary))
    (path/'timeline.csv').write_text('t,warning,forecast,watch,actor_alarm\n'
        '0,False,False,False,False\n0.4,False,True,False,False\n'
        '0.8,True,False,True,True\n1.2,False,False,False,False\n')
    return rec,plan


def test_control_counts_one_alarm_for_two_branches(tmp_path):
    rec,plan=sample(tmp_path)
    stats=audit(rec,tmp_path,plan)
    assert stats['alarms']==[.8] and stats['confirmed']==stats['actor']==1


@pytest.mark.parametrize('key',['actor','forecast','script','watch'])
def test_reject_changed_model(tmp_path,key):
    rec,plan=sample(tmp_path)
    plan[key]='different'
    with pytest.raises(ValueError,match='Provenance'):
        audit(rec,tmp_path,plan)


def test_shortened_exposure_rejected(tmp_path):
    rec,plan=sample(tmp_path)
    rec['duration']=3
    with pytest.raises(ValueError,match='Exposure'):
        audit(rec,tmp_path,plan)


def test_inconsistent_alarm_total_rejected(tmp_path):
    rec,plan=sample(tmp_path)
    path=tmp_path/'timeline.csv'
    path.write_text(path.read_text().replace('0.8,True','0.8,False'))
    with pytest.raises(ValueError,match='Exposure'):
        audit(rec,tmp_path,plan)
