"""Local recorded-video alarm. No annotations or network services required."""
import argparse
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import torch
from src import crowd_player as cp
from src.foundation_io import sha256,write_json,read_csv


def notify(sound):
    if not sound:
        return 'disabled'
    try:
        import winsound
        winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
        return 'requested'
    except (ImportError, RuntimeError, OSError):
        return 'unavailable'


def report(summary,elapsed,sound):
    alerts=summary['warnings']
    if (summary['fold']!=0 or not summary['first_only'] or not summary['pace']
        or summary['operational'] or len(alerts)>1 or summary['decisions']<1):
        raise ValueError('Unexpected player output')
    if not alerts:
        print('No research warning. A fight may still have occurred.',flush=True)
        return dict(status='no_warning',sound='not triggered')
    event=alerts[0]
    frame,console=event['t'],event['elapsed']
    if not (0<=frame<=console<=elapsed and math.isfinite(elapsed)):
        raise ValueError('Invalid alert clock')
    print(f'REVIEW VIDEO | possible physical fight | frame {frame:.3f}s | research only',flush=True)
    return dict(status='review',frame_s=frame,console_s=console,sound=notify(sound))


def run(video,out,sound=False):
    if out.exists():
        raise FileExistsError(out)
    if not video.is_file():
        raise FileNotFoundError(video)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    print('Loading fixed CPU model. Research use only. No emergency service is contacted.',flush=True)
    model=cp.Player(0)
    digest=sha256(video)
    if digest in model.excluded:
        raise ValueError('Training, development or locked input')
    print('Starting recorded-video analysis. Stops at the first warning.',flush=True)
    start=time.perf_counter()
    summary=model.play(video,out,first=True)
    outcome=report(summary,time.perf_counter()-start,sound)
    finished=time.perf_counter()-start
    ticks=read_csv(out/'timeline.csv')
    if len(ticks)!=summary['decisions'] or summary['video']!=digest:
        raise ValueError('Receipt mismatch')
    result=dict(**outcome,video_sha256=digest,operational=False,player=summary['player'],
        last_frame_s=float(ticks[-1]['t']),wrapper_elapsed_s=finished,script=sha256(__file__))
    write_json(out/'alarm.json',result)
    print('Saved',out/'alarm.json',flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',required=True,type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--sound',action='store_true',help='Request the local Windows notification sound')
    args=parser.parse_args()
    folder=args.out or Path('outputs/research_alarm')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run(args.video,folder,args.sound)
