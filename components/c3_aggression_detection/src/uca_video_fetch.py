"""Retrieve pinned UCF-Crime training videos for the caption bridge study."""
from pathlib import Path, PurePosixPath
from concurrent.futures import ThreadPoolExecutor
import json
import re
import time
from urllib.request import Request,build_opener,HTTPRedirectHandler
from urllib.error import HTTPError
from src.foundation_io import sha256,read_csv,write_json,write_new

ROOT=Path('data/uca_video_v1')
PILOT=Path('data/ucf_pilot_20261217')
OUT=Path('outputs/uca_video_v1')
CAPTIONS=Path('outputs/caption_bridge_v1/sources.csv')
REV='84441ac4fa14521ff8cf2373b53eb0894c3ecd3d'


def sources():
    dump=json.loads((PILOT/'files.json').read_text())
    if dump['sha']!=REV:
        raise ValueError('Mirror revision')
    train,test=[{Path(x.strip()).stem for x in (PILOT/f'Anomaly_{part}.txt').read_text().splitlines()}
                for part in ('Train','Test')]
    candidates=[r for r in read_csv(CAPTIONS) if r['tag']=='prior']
    rows=[]
    for r in candidates:
        k=r['source']
        if k not in train or k in test:
            continue
        paths=[s for s in dump['files'] if s.startswith('Anomaly-Videos-Part-') and PurePosixPath(s).name==k+'.mp4']
        if len(paths)!=1 or not re.fullmatch(r'Anomaly-Videos-Part-[123]/(Fighting|Assault|Abuse)/[A-Za-z0-9_]+\.mp4',paths[0]):
            raise ValueError(k)
        rows.append(dict(r,remote=paths[0]))
    if len(rows)!=35 or len({r['source'] for r in rows})!=35:
        raise ValueError('Split drift')
    return rows


class CheckRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        if not newurl.startswith('https://'):
            raise ValueError('Insecure redirect')
        self.size=int(headers['X-Linked-Size'])
        self.expected=headers['X-Linked-ETag'].strip('"')
        if self.size>250_000_000 or not re.fullmatch('[0-9a-f]{64}',self.expected):
            raise ValueError('Unexpected mirror metadata')
        return super().redirect_request(req,fp,code,msg,headers,newurl)


def fetch(row):
    import hashlib
    key=row['source']
    target=ROOT/(key+'.mp4')
    receipt=ROOT/(key+'.json')
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old['revision']!=REV or old['remote']!=row['remote'] or sha256(target)!=old['sha256']:
            raise ValueError('Changed data '+key)
        return old
    url='https://huggingface.co/datasets/AllenXeon/ucf_crime/resolve/'+REV+'/'+row['remote']
    for attempt in range(3):
        try:
            guard=CheckRedirect()
            with build_opener(guard).open(Request(url),timeout=75) as response:
                data=response.read(guard.size+1)
            if len(data)!=guard.size or hashlib.sha256(data).hexdigest()!=guard.expected:
                raise ValueError('Content mismatch '+key)
            write_new(target,data)
            item=dict(revision=REV,remote=row['remote'],sha256=guard.expected,size=guard.size)
            write_json(receipt,item)
            print(key,len(data),flush=True)
            return item
        except Exception as exc:
            print(key,type(exc).__name__,getattr(exc,'code',''),flush=True)
            if attempt==2:
                return None
            time.sleep(2**attempt)


if __name__=='__main__':
    rows=sources()
    write_json(OUT/'manifest.json',dict(sha=REV,captions=sha256(CAPTIONS),rows=rows))
    with ThreadPoolExecutor(3) as pool:
        entries=list(pool.map(fetch,rows))
    print('Verified',sum(x is not None for x in entries),'of',len(rows))
    if all(entries):
        write_json(OUT/'receipts.json',entries)
    else:
        raise SystemExit(1)
