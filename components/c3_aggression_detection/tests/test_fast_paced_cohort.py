import json
import pytest
from src import fast_paced_cohort as m


@pytest.mark.parametrize('wall,result',[(None,'no_precontact'),(5,'no_precontact'),
    (5.1,'no_precontact'),(1.999,'premature'),(2,'timely'),(4,'timely'),(4.001,'late')])
def test_first_delivery(wall,result):
    assert m.classify(5,wall)==result


def sample(folder):
    row=dict(key='a',fold=2,actor='A',forecast='B',digest='v',contact=2.,expected=.8)
    s=dict(fast_watch=True,first_only=True,actor_only=True,ahead=True,playback_paced=True,
           video='v',fold=2,threads=4,script=m.sha256(m.vm.__file__),
           watch_script=m.sha256(m.bm.__file__),actor_checkpoint='A',forecast_checkpoint='B',
           decisions=3,warnings=[dict(t=.8,elapsed=1.2)])
    (folder/'summary.json').write_text(json.dumps(s))
    (folder/'timeline.csv').write_text('t,elapsed,warning\n0,0.1,False\n0.4,0.5,False\n0.8,1.2,True\n')
    return row


def test_delay_changes_class(tmp_path):
    result=m.score(sample(tmp_path),tmp_path)
    assert result['match'] and result['frame_status']=='timely' and result['status']=='late'


@pytest.mark.parametrize('change',['extra','future','incomplete','identity'])
def test_invalid_evidence_rejected(tmp_path,change):
    row=sample(tmp_path)
    path=tmp_path/'timeline.csv'
    data=path.read_text()
    if change=='extra':
        data=data.replace('0.5,False','0.5,True')
    if change=='future':
        data=data.replace('0.5,False','0.3,False')
    if change=='incomplete':
        data=data.replace('1.2,True','1.2,False')
        summary=tmp_path/'summary.json'
        meta=json.loads(summary.read_text())
        meta['warnings']=[]
        summary.write_text(json.dumps(meta))
    if change=='identity':
        row['digest']='wrong'
    path.write_text(data)
    with pytest.raises(ValueError):
        m.score(row,tmp_path)
