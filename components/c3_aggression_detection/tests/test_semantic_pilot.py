"""Local unit tests + archived results checks for semantic transfer."""
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from src import semantic_pilot as s
from src.phase_audit import chance


def test_uniform_shift_reference():
    assert chance([],12)==0
    assert chance([1.2],10)==pytest.approx(.2)
    assert chance([1.,6.],10)==0
    for times in [[1.,2.],[2.,4.,4.1],[1.,9.5]]:
        phases=np.arange(.0005,10,.001)
        first=np.min((phases[:,None]+np.array(times))%10,axis=1)
        assert chance(times,10)==pytest.approx(np.mean((first>=7)&(first<=9)))


def test_prefix_invariance():
    x=torch.randn(30,10,dtype=torch.double)
    short=s.temporal(x[:10])
    x[10:]+=1e6
    torch.testing.assert_close(short,s.temporal(x)[:10])


def test_past_frames_only():
    times=[0.,.401,.8,1.2]
    idx=s.frame_numbers(times,29.97)
    assert np.all(idx/29.97<=np.array(times)+1e-7)
    with pytest.raises(ValueError):
        s.frame_numbers([0,.001],30.)


def test_threshold_matches_first_alarm():
    cs=[dict(video_id=k,start=0.,end=4.,records=[dict(t_s=.4*i,segment_id=0) for i in range(10)])
        for k in ('event','background')]
    labels={k:dict(contact_s=t,kind='toy',frame_interval_s=.04) for k,t in [('event',4.),('background',None)]}
    scores=[[.1]*4+[.9]*6,[.2]*10]
    threshold,summary=s.calibrate((cs,labels),scores)
    assert summary['timely']==1 and summary['false_alarms']==0 and .2<threshold<.9


def test_inactive_criterion():
    cs=[dict(video_id=k,start=0.,end=4.,records=[dict(t_s=.4*i,segment_id=0) for i in range(10)])
        for k in ('event','background')]
    labels={k:dict(contact_s=t,kind='toy',frame_interval_s=.04) for k,t in [('event',4.),('background',None)]}
    threshold,summary=s.calibrate((cs,labels),[[.1]*10,[.8]*10])
    assert summary['silent']==1 and threshold>.8


def test_results():
    if not (s.OUT/'comparison.json').exists():
        pytest.skip('Run study first')
    report=s.raw.read(s.OUT/'comparison.json')
    plan=s.raw.read(s.OUT/'plan.json')
    assert len(plan['fit_extra'])==23 and len(plan['dev_extra'])==7
    for name,rows in report['records'].items():
        assert len(set(r['source'] for r in rows))==len(rows)==44
        extra=report['additional'][name]
        assert len(set(r['source'] for r in extra))==len(extra)==9
        hits=alerts=total=0
        exposure=0.
        for r in rows+extra:
            fit,dev,held,control=plan['folds'][r['fold']]
            assert r['source'] not in fit+dev+plan['fit_extra']+plan['dev_extra']
            assert r['source'] in held+control+plan['extra']
            assert all(r['start_s']<=t<r['end_s'] for t in r['warnings'])
            if r['contact_s'] is not None:
                total+=1
                hits+=int(bool(r['warnings']) and 1<=r['contact_s']-r['warnings'][0]<=3)
            else:
                exposure+=r['end_s']-r['start_s']
                alerts+=len(r['warnings'])
        summary=report['summary'][name]
        assert total==26 and hits==summary['timely']
        assert exposure==pytest.approx(2697.05333333)
        assert alerts==summary['false_alarms']+summary['extra_alarms']
