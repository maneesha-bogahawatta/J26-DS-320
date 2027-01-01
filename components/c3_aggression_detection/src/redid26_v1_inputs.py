"""Fill missing full-prefix RGB caches for the V1 paired audit."""
import numpy as np
from src.redid26_inputs import ROOT, SOURCE, raw
from src.contact_gpu_inputs import archive_context
from src.crossfit_cpu import previous

WORK=ROOT/'v1_prefix'


def timeline(fps,end):
    frames=[]
    next_sample=0.
    last=-1.
    for i in range(int(round(end*fps))):
        t=i/fps
        if t+1e-8<next_sample:
            continue
        next_sample+=1/15.
        if t-last>=.4-1e-8:
            frames.append(i)
            last=t
    return frames


def prepare():
    rgb=WORK/'inputs/rgb'
    rgb.mkdir(parents=True,exist_ok=False)
    audit=raw.read(SOURCE)['records']
    contexts=[]
    for r in raw.read(ROOT/'roster.json'):
        if r['group'] not in ('fit','development'):
            continue
        key=r['key']
        frames=timeline(r['fps'],r['end'])
        records=[dict(t_s=i/r['fps'],segment_id=0,ids=[],score=None,train_target=None,
                      source_frame_number=i) for i in frames]
        meta=dict(source_fps=r['fps'],source_frames=audit[key]['read_frames'])
        archive_context(rgb,{key:'external_evaluation'},
                        dict(video_id=key,video=r['video'],content_sha256=r['digest']),{},
                        dict(frame_index=np.asarray(frames),segment_id=np.zeros(len(frames),int)),meta,records)
        contexts.append(dict(video_id=key,group=key,role='external_evaluation',start=0.,
                    end=r['end'],duration=meta['source_frames']/r['fps'],onset=None,records=records,
                    rgb_sha256=raw.sha256(rgb/(key+'.npz')),source_sha256=r['digest']))
    if len(contexts)!=20:
        raise ValueError('Expected 20 previously cropped recordings')
    raw.write_json(WORK/'inputs/benchmark.json',dict(schema='c3_vjepa_contact_input_v1',contexts=contexts))


if __name__=='__main__':
    if not (WORK/'inputs/benchmark.json').exists():
        prepare()
    previous.encode(WORK)
