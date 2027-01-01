"""Complete truncated RGB score streams from the same pre-contact video prefixes."""
from pathlib import Path
import cv2
import torch
from src import shifted_recurrence as h
from src.foundation_io import write_json,sha256

OUT=Path('outputs/rgb_phase_tail_v1')
read=h.read


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    plan=read(h.OUT/'plan.json')
    roster=[r for r in plan['roster'] if 'contact' in r]
    states=[h.pc.states(i) for i in range(5)]
    write_json(OUT/'plan.json',dict(code=sha256(__file__),base=sha256(h.OUT/'plan.json'),
                                  models=[s[2] for s in states],prefix=sha256(h.shift.__file__)))
    encoder=None
    checks={}
    for r in roster:
        k=r['key']
        p=Path(r['video'])
        a,f,hashes=states[r['fold']]
        if k in f['train']+f['dev'] or sha256(p)!=r['digest'] or [r['actor'],r['forecast']]!=hashes:
            raise ValueError('Source mismatch')
        expected=[v['t'] for v in read(h.OUT/(k+'.json'))['trace']]
        prior=read(h.shift.OUT/(k+'.json'))
        dest=OUT/(k+'.json')
        if len(expected)==len(prior):
            rows=prior
        elif dest.exists():
            rows=read(dest)
        else:
            print('Completing',k,len(prior),len(expected),flush=True)
            if encoder is None:
                encoder=h.pc.vision()
            monitor=h.pc.cp.bm.Monitor(f,a)
            rows=[]
            for t,s,frame in h.shift.shifted(p,h.s.vm.Ring()):
                if t>=r['contact']:
                    break
                x=monitor.step(t,torch.from_numpy(h.s.vm.am.encode(frame,*encoder)),s)
                rows.append(dict(t=t,appearance=x['appearance'],margin=x['margin']))
        if [v['t'] for v in rows]!=expected or max(expected)>=r['contact']:
            raise ValueError('Clock drift')
        if any(abs(x[n]-y[n])>1e-5 for x,y in zip(prior,rows) for n in ('appearance','margin','t')):
            raise ValueError('Prefix drift')
        write_json(dest,[{n:v[n] for n in ('t','appearance','margin')} for v in rows])
        checks[k]=sha256(dest)
    write_json(OUT/'hashes.json',checks)


if __name__=='__main__':
    run()
