"""Audit shifted frame coverage from video metadata, independent of the warning logic."""
import csv
import json
from pathlib import Path
import cv2
from src.foundation_io import write_json,write_csv,sha256

ROOT=Path('outputs/phase_shift_20261225')


def clock(fps,contact):
    # Each 15 Hz sampling instant maps to its first available video frame.
    from math import ceil
    frames=[]
    for j in range(ceil(contact*15)):
        frame=ceil(j*fps/15-1e-8)
        t=frame/fps
        if t>=contact or t<.2-1e-9:
            continue
        if not frames or frame-frames[-1]>=.4*fps-1e-7:
            frames.append(frame)
    return [n/fps for n in frames]


def verify(times,trace):
    t=[row['t'] for row in trace]
    if not t or t!=times[:len(t)] or any(row['warning'] for row in trace[:-1]):
        raise ValueError('Bad clock or first alert')
    if not trace[-1]['warning'] and len(t)!=len(times):
        raise ValueError('Short silent recording')
    return t[-1] if trace[-1]['warning'] else None


def run():
    plan=json.loads((ROOT/'plan.json').read_text())
    with (ROOT/'events.csv').open() as f:
        rows={r['key']:r for r in csv.DictReader(f)}
    results=[]
    for r in plan['records']:
        k=r['key']
        path=Path(r['video'])
        if sha256(path)!=r['digest']:
            raise ValueError('Source drift')
        cap=cv2.VideoCapture(str(path))
        fps=cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        expected=clock(fps,r['contact'])
        trace=json.loads((ROOT/(k+'.json')).read_text())
        first=verify(expected,trace)
        record=rows[k]
        if first!=(float(record['shifted']) if record['shifted'] else None):
            raise ValueError('First event mismatch')
        results.append(dict(key=k,decisions=len(trace),available=len(expected),
                            start=expected[0],end=trace[-1]['t'],fps=fps,first=first,
                            lead=None if first is None else r['contact']-first,
                            stable=record['base']==record['status']=='timely'))
    if len(results)!=26 or len(rows)!=26:
        raise ValueError('Invalid population')
    write_csv(ROOT/'coverage.csv',results)
    summary=dict(verified_ticks=sum(r['decisions'] for r in results),
                 stable=[r['key'] for r in results if r['stable']],code=sha256(__file__))
    write_json(ROOT/'coverage.json',summary)
    print(summary)


if __name__=='__main__':
    run()
