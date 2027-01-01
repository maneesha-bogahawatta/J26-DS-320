from pathlib import Path
import json
import numpy as np
import pytest
import torch

from src import entry_monitor as mon,entry_challenge as ec
from src.foundation_io import sha256
from src.rgb_onset_pilot import LinearReadout


def test_entry_measures_transition_and_resets():
    g=ec.Entry()
    for t in [0.,.4,.8]:
        assert not g.step(t,0,0,False)[0]
    assert g.step(1.2,0,1,True)[0]
    assert not g.step(1.6,0,1,True)[0]
    assert not g.step(2.,1,1,True)[0]
    assert not g.step(5.,1,1,True)[0]


def test_no_alarm_from_silence_or_visibility_alone():
    g=ec.Entry()
    for t in np.arange(0,5,.4):
        assert not g.step(t,0,0,True)[0]
    assert not g.step(5.2,0,1,False)[0]


def test_short_clip_and_gap_handling():
    h=LinearReadout(5)
    rt=ec.Predictor(h,dict(threshold=.7))
    assert rt.update(.1,None)['score'] is None
    assert not rt.update(.5,None)['candidate']
    with pytest.raises(ValueError):
        rt.update(.2,None)
    with pytest.raises(ValueError):
        rt.update(.9,np.array([1.,np.nan]))


def test_stream_head_matches_offline_features_and_segment_resets():
    torch.manual_seed(219)
    model=LinearReadout(5)
    head=ec.Predictor(model,dict(threshold=.7))
    feat=np.random.default_rng(221).normal(size=(42,2)).astype(np.float32)
    times=[i*.4 for i in range(len(feat))]
    records=[dict(t_s=t,segment_id=int(t>7.)) for t in times]
    current,previous,gap=ec.causal_pairs(records,list(range(len(feat))))
    x=np.zeros((len(feat),5),np.float32)
    x[:,:2]=feat
    x[current,2:4]=(feat[current]-feat[previous])/gap[:,None]
    x[current,4]=1.
    with torch.inference_mode():
        expected=model(torch.from_numpy(x)).sigmoid().numpy()
    result=[head.update(t,v,r['segment_id'])['score'] for t,v,r in zip(times,feat,records,strict=True)]
    np.testing.assert_allclose(result,expected,rtol=1e-5,atol=1e-6)
    assert len(head.history)<=8


@pytest.mark.skipif(not (ec.ctl.ROOT/'plan.json').exists(),reason='Local validation data unavailable')
def test_new_validation_excludes_existing_study():
    cfg=ec.read(ec.ctl.ROOT/'plan.json')
    seen=set(ec.ctl.cf.dr.rp.streams()[0])
    locked={r['video_id']:r for r in ec.ctl.cpu.p.load_locked(ec.ctl.cpu.p.LOCKED) if r['split']=='val'}
    rows=[r for group in cfg['stages'] for r in group]
    assert len({r['group'] for r in rows})==len({r['content_sha256'] for r in rows})==len(rows)==12
    assert cfg['locked']==sha256(ec.ctl.cpu.p.LOCKED)
    for r in rows:
        k=r['video_id']
        assert k not in seen and k.startswith('n_') and not json.loads(locked[k]['intervals'])
        assert r['content_sha256']==locked[k]['content_sha256'] and r['group']==locked[k]['leakage_group']


@pytest.mark.skipif(not (ec.ctl.ROOT/'0/features/encoding.json').exists(),reason='Local cache unavailable')
def test_live_jpeg_and_first_windows_are_identical_to_reference():
    d=ec.ctl.ROOT/'0'
    c=ec.read(d/'inputs/benchmark.json')['contexts'][0]
    from src.vjepa21_extract import decode_frame
    with np.load(d/'inputs/rgb'/(c['video_id']+'.npz')) as z:
        idx,windows,raw,off=[z[n] for n in ('decision_indices','clip_frames','jpeg','offsets')]
    checked=0
    for row in mon.frames(c['video']):
        if row['clip'] is None:
            continue
        r=c['records'][idx[checked]]
        assert row['frame']==r['source_frame_number']
        expected=np.stack([decode_frame(raw,off,i) for i in windows[checked]])
        np.testing.assert_array_equal(row['clip'],expected)
        checked+=1
        if checked==4:
            break
    assert checked==4


@pytest.mark.skipif(not (ec.OUT/'results.json').exists(),reason='Local challenge incomplete')
def test_all_controls_present_no_extra_alarms():
    data=ec.read(ec.OUT/'results.json')
    rows=data['records']
    assert len({r['source'] for r in rows})==len(rows)==12
    assert sum(r['seconds'] for r in rows)==pytest.approx(1056.)
    for row in rows:
        assert set(row['entry'])<=set(row['V1'])
        assert row['scored']>0
    for key in ['V1','entry']:
        count=sum(len(r[key]) for r in rows)
        assert data['stats'][key]['n']==count
        assert data['stats'][key]['per_hour']==pytest.approx(count*3600/1056)
