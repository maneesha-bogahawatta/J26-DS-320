"""VSD audio-only proxy study. Cut at each decision before converting sample rate."""
import io
import wave
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import cv2
import numpy as np
from src import xd_audio_windows as aw
from src.foundation_io import write_new, write_json, sha256

DATA = Path('data/dataset/Audio-based Violence Detection')
OUT = Path('outputs/vsd_prefix_20261225')


def inventory():
    files = {f.stem:f for f in DATA.rglob('*.wav')}
    with zipfile.ZipFile(DATA/'VSD.xlsx') as z:
        strings = [''.join(v.itertext()) for v in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        rows = ET.fromstring(z.read('xl/worksheets/sheet1.xml')).findall('.//{*}row')
    records = {}
    group = key = None
    for row in rows[1:]:
        cells = {c.get('r')[0]:strings[int(c.findtext('{*}v'))] if c.get('t')=='s'
                 else c.findtext('{*}v') for c in row}
        group = cells.get('A') or group
        if cells.get('B'):
            key = cells['B']
            normal = key.startswith('noviolence_')
            if key in records or (not normal and not key.startswith(group)):
                raise ValueError(key)
            records[key] = dict(group=key if normal else group, onset=None,
                                path=str(files[key]), duration=float(cells['C']))
        if cells.get('D') and not key.startswith('noviolence_'):
            t = float(cells['D'])
            old = records[key]['onset']
            records[key]['onset'] = t if old is None else min(old,t)
    for key,r in records.items():
        if (r['onset'] is None) != key.startswith('noviolence_'):
            raise ValueError(key)
    return records


def sample(data):
    x = np.frombuffer(data,dtype='<i2').reshape(44100,2).mean(axis=1,dtype=np.float32)/32768.
    return cv2.resize(x[:,None],(1,aw.SR),interpolation=cv2.INTER_AREA).ravel()[-aw.WINDOW:]


def extract():
    records = inventory()
    model = aw.Sound().session
    for key,r in records.items():
        path = Path(r['path'])
        r['sha256'] = sha256(path)
        with wave.open(str(path)) as f:
            if f.getparams()[:3] != (2,2,44100):
                raise ValueError(key)
            seconds = f.getnframes()/44100
            r['seconds'] = seconds
            end = int(seconds) if r['onset'] is None else min(int(seconds),int(np.ceil(r['onset']))-1)
            r['ticks'] = max(0,end)
            if end<1:
                continue
            features = []
            for t in range(1,end+1):
                x = sample(f.readframes(44100))
                emb = model.run(['output_1'],{model.get_inputs()[0].name:x})[0]
                if emb.shape != (1,1024) or not np.isfinite(emb).all():
                    raise ValueError(key)
                features.append(emb[0])
        stream = io.BytesIO()
        np.save(stream,np.stack(features),allow_pickle=False)
        write_new(OUT/(key+'.npy'),stream.getvalue())
        print(key,end,flush=True)
    write_json(OUT/'index.json',dict(rows=records,model=aw.MODEL_SHA,code=sha256(__file__),
                                    workbook=sha256(DATA/'VSD.xlsx')))


if __name__=='__main__':
    extract()
