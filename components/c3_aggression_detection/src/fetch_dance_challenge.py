"""Fetch only the 25 remaining publisher dance recordings, with exclusive writes."""
from pathlib import Path
import urllib.request
import time
import shutil

BASE='https://loki.disi.unitn.it/~ReDID/REDID_small/dancing/vids/'
ROOT=Path('data/redid_dancing_controls_v1')


def main():
    for i in range(5,30):
        dest=ROOT/f'dancing_{i:03d}_small.avi'
        if dest.exists():
            continue
        for retry in range(4):
            tmp=dest.with_suffix(f'.{time.time_ns()}.partial')
            try:
                with urllib.request.urlopen(BASE+dest.name,timeout=70) as response:
                    if response.status!=200 or response.url!=BASE+dest.name:
                        raise ValueError('Unexpected source')
                    size=int(response.headers['Content-Length'])
                    if not 1024<size<500_000_000:
                        raise ValueError('Unexpected length')
                    with tmp.open('xb') as f:
                        shutil.copyfileobj(response,f,1024*256)
                with tmp.open('rb') as f:
                    header=f.read(12)
                if tmp.stat().st_size!=size or header[:4]!=b'RIFF' or header[8:12]!=b'AVI ':
                    raise ValueError('Invalid download')
                tmp.rename(dest)
                print(dest,size,flush=True)
                break
            except OSError as err:
                print(err,flush=True)
                if retry==3:
                    raise
                time.sleep(3)


if __name__=='__main__':
    main()
