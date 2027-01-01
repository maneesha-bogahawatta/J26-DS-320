"""Reproduce decoder diagnostics with per-source stderr and full sampled frame counts."""
import sys
import json
import subprocess
from pathlib import Path
import cv2
from src.foundation_io import write_json,sha256

ROOT=Path('outputs/phase_controls_20261225')


def scan():
    for r in json.loads((ROOT/'plan.json').read_text())['rows']:
        print('SOURCE '+r['key'],file=sys.stderr,flush=True)
        cap=cv2.VideoCapture(r['path'],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
        end=round(r['fps']*(r['start']+r['seconds']))
        for i in range(end):
            if not cap.grab():
                print('Missing frame',i,file=sys.stderr,flush=True)
                break
        cap.release()


def run():
    p=subprocess.run([sys.executable,'-B','-m','src.phase_decode_check','scan'],capture_output=True,text=True,check=True)
    reports={}
    for line in p.stderr.splitlines():
        if line.startswith('SOURCE '):
            key=line.split()[1]
            reports[key]=[]
        elif line.strip():
            reports[key].append(line)
    if len(reports)!=68:
        raise ValueError('Missing source')
    flagged={k for k,v in reports.items() if v}
    print(flagged)
    stats={}
    for name in ('primary','shifted','either'):
        events=json.loads((ROOT/'both.json').read_text())['alarms']
        n=sum(len(r[name]) for r in events if r['key'] not in flagged)
        exposure=sum(r['seconds'] for r in json.loads((ROOT/'plan.json').read_text())['rows'] if r['key'] not in flagged)
        stats[name]=dict(n=n,seconds=exposure,rate=3600*n/exposure)
    print(stats)
    write_json(ROOT/'decode.json',dict(code=sha256(__file__),flagged=sorted(flagged),stats=stats))


if __name__=='__main__':
    scan() if len(sys.argv)>1 else run()
