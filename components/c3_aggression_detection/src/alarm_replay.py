"""Build a local, silent evaluation replay from a recorded warning and a published boundary."""
import argparse
import base64
import json
from pathlib import Path
import cv2
from src import audit_redid_pair_annotations as ann
from src.foundation_io import sha256,read_csv,write_new


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def evidence(folder):
    result=read(folder/'alarm.json')
    summary=read(folder/'summary.json')
    ticks=read_csv(folder/'timeline.csv')
    if (result['status']!='review' or summary['operational'] or not summary['pace']
            or summary['video']!=result['video_sha256'] or len(summary['warnings'])!=1
            or len(ticks)!=summary['decisions'] or not ticks or ticks[-1]['warning']!='True'
            or any(x['warning']!='False' for x in ticks[:-1])):
        raise ValueError('Require one recorded first warning')
    event=summary['warnings'][0]
    frame,elapsed=result['frame_s'],result['console_s']
    if not (frame==event['t']==float(ticks[-1]['t']) and elapsed==event['elapsed']==float(ticks[-1]['elapsed'])
            and 0<=frame<=elapsed):
        raise ValueError('Inconsistent warning times')
    records=[r for r in read(ann.ROOT/'download.json')['members'] if r['sha256']==summary['video']]
    if len(records)!=1:
        raise ValueError('Missing publisher match')
    r=records[0]
    path=ann.ROOT/r['file']
    if sha256(path)!=r['sha256']:
        raise ValueError('Video changed')
    return path,r['first_contact_frame'],frame,elapsed


def build(folder):
    path,stop,frame,elapsed=evidence(folder)
    render(folder,path,stop,frame,elapsed)


def render(folder,path,stop,frame,elapsed):
    cap=cv2.VideoCapture(str(path))
    frames=[]
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not 8<=fps<=120 or not elapsed<stop/fps:
            raise ValueError('This replay requires a pre-contact warning')
        start=max(0,int((frame-6)*fps))
        for i in range(stop+1):
            if not cap.grab():
                raise ValueError('Short recording')
            if i<start:
                continue
            ok,img=cap.retrieve()
            if not ok:
                raise ValueError('Missing frame')
            ok,jpg=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,85])
            if not ok:
                raise ValueError('JPEG failure')
            frames.append(base64.b64encode(jpg).decode('ascii'))
    finally:
        cap.release()
    data=dict(fps=fps,start=start,stop=stop,frame=frame,warning=elapsed,
              source=path.stem,frames=frames)
    html=Path(__file__).with_name('alarm_replay.html').read_text(encoding='utf-8')
    write_new(folder/'replay.html',html.replace('__DATA__',json.dumps(data).replace('<','\\u003c')))
    print(folder/'replay.html',len(frames),stop/fps-elapsed)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    build(parser.parse_args().folder)
