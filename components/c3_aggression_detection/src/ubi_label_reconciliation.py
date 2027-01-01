"""Reconcile saved validation records to publisher files. Never infer first contact."""
import csv
import json
import math
from pathlib import Path

import cv2

ROOT = Path('outputs')


def read_index(path, key):
    result = {}
    with path.open(encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            if row['split'] != 'val':
                continue
            if row[key] in result:
                raise ValueError('Duplicate validation ID')
            result[row[key]] = row
    return result


def check(row, labels, fps, frames, publisher):
    if not math.isfinite(fps) or fps <= 0 or not frames or len(labels) != frames:
        raise ValueError('Frame count or clock mismatch')
    if set(labels) - {'0','1'} or publisher['independently_verified_contact_s']:
        raise ValueError('Unexpected label type')
    onset = labels.index('1') / fps if '1' in labels else None
    expected = 'weak_no_fight_recording' if onset is None else 'weak_fight_intervals'
    if publisher['label'] != expected:
        raise ValueError('Label conflict')
    start,end = row['start_s'],row['end_s']
    if not 0 <= start < end <= frames/fps + 1e-6:
        raise ValueError('Interval outside media')
    for stamp in [row['proxy_time_s'],publisher['publisher_onset_s'] or None]:
        if (stamp is None) != (onset is None) or (onset is not None and
                not math.isclose(onset,float(stamp),abs_tol=1e-6,rel_tol=0)):
            raise ValueError('Publisher onset mismatch')
    if onset is not None and (start!=0 or not 3<=onset<=end):
        raise ValueError('Incomplete first-event history')
    return dict(weak_start_s=onset, full=start==0 and abs(end-frames/fps)<=1e-6)


def index(rows):
    result = {}
    for row in rows:
        key = row['source']
        times = row['warnings']
        if key in result or times!=sorted(set(times)) or any(
                not row['start_s']<=t<row['end_s'] for t in times):
            raise ValueError('Invalid recording or warning history')
        result[key]=row
    return result


def summarize(rows, facts):
    events = [k for k in rows if facts[k]['weak_start_s'] is not None]
    controls = [k for k in rows if facts[k]['weak_start_s'] is None]
    def exposure(keys):
        seconds=sum(rows[k]['end_s']-rows[k]['start_s'] for k in keys)
        alarms=sum(len(rows[k]['warnings']) for k in keys)
        return dict(n=len(keys),seconds=seconds,alarms=alarms,
                    per_hour=alarms*3600/seconds if seconds else None)
    leads = [facts[k]['weak_start_s']-rows[k]['warnings'][0] for k in events if rows[k]['warnings']]
    hits = sum(1-1e-8<=d<=3+1e-8 for d in leads)
    return dict(verified_first_contact_recall=None,verified_events=0,
                weak_events=len(events),timely=hits,weak_recall=hits/len(events) if events else None,
                full_event_videos=sum(facts[k]['full'] for k in events),
                silent_events=len(events)-len(leads),all_controls=exposure(controls),
                complete_controls=exposure([k for k in controls if facts[k]['full']]),
                excerpt_controls=exposure([k for k in controls if not facts[k]['full']]))


def run():
    archive=json.loads((ROOT/'crossfit_cpu_v1/comparison.json').read_text())
    pool=json.loads((ROOT/'raw_trial_cpu_v1/sequence_v1/comparison.json').read_text())
    models={k:index(archive[k]['UBI']['records']) for k in ('V1','crossfit')}
    models['pool']=index(pool['records'])
    def roster(rows):
        return {k:(v['start_s'],v['end_s'],v['proxy_time_s']) for k,v in rows.items()}
    if any(roster(rows)!=roster(models['V1']) for rows in models.values()):
        raise ValueError('Unpaired archive')
    meta=read_index(Path('data/foundation/v1/ubi_locked.csv'),'video_id')
    published=read_index(ROOT/'first_contact_annotations_v2/ubi_publisher_labels.csv','source')
    facts={}
    seen=set()
    for k,row in models['V1'].items():
        m=meta[k]
        group=m['leakage_group']
        if not group or group in seen:
            raise ValueError('Non-unique validation group')
        seen.add(group)
        cap=cv2.VideoCapture(m['video'])
        try:
            fps=cap.get(cv2.CAP_PROP_FPS)
            frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()
        labels=Path(m['source_annotation']).read_text(encoding='utf-8-sig').splitlines()
        try:
            facts[k]=check(row,labels,fps,frames,published[k])
        except ValueError as exc:
            raise ValueError(k) from exc
    results={k:summarize(rows,facts) for k,rows in models.items()}
    out=ROOT/'ubi_reconciliation_20261216.json'
    with out.open('x') as stream:
        json.dump(dict(endpoint='UBI weak segment start',models=results,sources=facts),
                  stream,indent=2,allow_nan=False)
    print(results)


if __name__=='__main__':
    run()
