"""Local evaluation replay of UCF segment timing. No raw data is uploaded."""
from pathlib import Path
import base64
import json
import cv2
from src import scene_delivery as delivery
from src.foundation_io import write_new,sha256,read_csv


def template():
    html=Path(__file__).with_name('alarm_replay.html').read_text(encoding='utf8')
    a=html.index('<footer>')
    b=html.index('</footer>',a)
    html=html[:a]+"""<footer>UCF-Crime uses anomaly segment boundaries. First physical contact was not verified.
    This silent recording replays an exploratory CPU result. In four recordings one warning was timely,
    one was premature and two were missed. Six false alarms occurred in 12.8 minutes of normal footage.
    The player stops at the segment boundary. No live model runs here."""+html[b:]
    html=html.replace('Re-DID','UCF-Crime').replace('Published contact','Segment start')
    html=html.replace('published contact frame','published anomaly segment start')
    html=html.replace('Measured lead time','Lead to anomaly segment')
    if 'contact' in html.replace('First physical contact','').replace("'contact'","").replace('id="contact"','').replace('contact:end',''):
        raise ValueError('Unreviewed template change')
    return html


def build():
    root=delivery.ROOT
    study=delivery.read(root/'plan.json')
    expected={r['key']:r['ready'] for r in delivery.read(delivery.study.ROOT/'ucf.json')}
    summary=read_csv(root/'summary.csv')
    controls=next(r for r in read_csv(delivery.study.ROOT/'ucf.csv') if r['method']=='ready')
    if len(summary)!=4 or int(controls['alarms'])!=6 or sum(r['timely']=='True' for r in summary)!=1:
        raise ValueError('Study drift')
    for item in study['items']:
        key=item['key']
        trace=delivery.read(root/(key+'.json'))
        result=delivery.evaluate(trace,item['onset'],expected[key])
        if result['frame'] is None:
            continue
        if sha256(item['video'])!=item['digest']:
            raise ValueError('Video drift')
        fps=item['fps']
        stop=round(item['onset']*fps)
        start=max(0,int((result['frame']-4)*fps))
        frames=[]
        for _,im in delivery.lc.fc.view.frames(item['video'],range(start,stop+1)):
            ok,buf=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,85])
            if not ok:
                raise ValueError('JPEG')
            frames.append(base64.b64encode(buf).decode('ascii'))
        data=dict(source=key,fps=fps,start=start,stop=stop,warning=result['elapsed'],
                  frame=result['frame'],frames=frames)
        output=root/(key+'.html')
        write_new(output,template().replace('__DATA__',json.dumps(data).replace('<','\\u003c')))
        print(output,len(frames),result['lead'])


if __name__=='__main__':
    build()
