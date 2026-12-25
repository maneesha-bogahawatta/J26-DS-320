"""Same-file past audio, synchronized by timestamps. No cue is a verified label."""
import csv
from pathlib import Path
import sys
import numpy as np
from src.audio_events import CUE_NAMES
from src.foundation_io import sha256

ROOT=Path('outputs/xd_pair_20261225')
MODEL_SHA='844ee869ca5426d12c6aa1876280c40099487bda74827da1ccbeeaffbe7143dd'
SR=16000
WINDOW=15600


def window(audio,t):
    # Reserve 125 ms of lag for codec packets and filter delay.
    end=int(np.floor((t-.125)*SR+1e-7))
    if end<WINDOW or end>len(audio):
        return None
    clip=audio[end-WINDOW:end]
    return clip.copy() if np.isfinite(clip).all() else None


def decode(path,duration):
    sys.path.insert(0,str((ROOT/'deps').resolve()))
    import av
    wave=np.full(int(np.ceil(SR*duration)),np.nan,dtype=np.float32)
    ready=np.full(len(wave),np.inf)
    with av.open(str(path)) as media:
        video=media.streams.video[0]
        if video.start_time is None:
            raise ValueError('Missing video origin')
        origin=float(video.start_time*video.time_base)
        if not media.streams.audio:
            return wave,ready
        resampler=av.AudioResampler(format='fltp',layout='mono',rate=SR)
        for frame in media.decode(audio=0):
            if frame.pts is None:
                raise ValueError('Missing audio timestamp')
            start=float(frame.pts*frame.time_base)-origin
            stop=start+frame.samples/frame.sample_rate
            if stop>duration:
                break
            for chunk in resampler.resample(frame):
                if chunk.pts is None:
                    raise ValueError('Missing resampling timestamp')
                i=round((float(chunk.pts*chunk.time_base)-origin)*SR)
                j=i+chunk.samples
                a,b=max(0,i),min(len(wave),j)
                if b<=a:
                    continue
                wave[a:b]=chunk.to_ndarray().reshape(-1)[a-i:b-i]
                ready[a:b]=stop
    return wave,ready


def past(audio,ready,t):
    x=window(audio,t)
    if x is None:
        return None
    stamps=window(ready,t)
    if stamps is None or np.max(stamps)>t:
        return None
    return x


class Sound:
    def __init__(self):
        sys.path.insert(0,str(Path('data/clip_cpu_20261219/libs').resolve()))
        import onnxruntime as ort
        model=ROOT/'yamnet.onnx'
        if sha256(model)!=MODEL_SHA:
            raise ValueError('Model checksum')
        with (ROOT/'yamnet_class_map.csv').open(encoding='utf-8-sig') as file:
            mapping={row['display_name']:int(row['index']) for row in csv.DictReader(file)}
        if len(mapping)!=521 or set(mapping.values())!=set(range(521)):
            raise ValueError('Class mapping')
        self.indices=[mapping[k] for k in CUE_NAMES]
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=1
        opt.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(model),opt,providers=['CPUExecutionProvider'])

    def __call__(self,x):
        if x.shape!=(WINDOW,) or not np.isfinite(x).all():
            raise ValueError('Unexpected input')
        scores=self.session.run(None,{self.session.get_inputs()[0].name:np.clip(x,-1,1).astype(np.float32)})[0]
        if scores.shape!=(1,521) or not np.isfinite(scores).all() or scores.min()<0 or scores.max()>1:
            raise ValueError('Model output '+str(scores.shape))
        return dict(zip(CUE_NAMES,scores[0,self.indices].tolist(),strict=True))
