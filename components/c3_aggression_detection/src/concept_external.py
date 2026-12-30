"""Frozen CLIP trajectory readout on held UCF activity prefixes."""
import io
import numpy as np
import torch
from torch.nn import functional as F
from src import concept_path as cp,ucf_prefix_compare as case,phase_controls as pc
from src.foundation_io import sha256,write_json,write_new

OUT=case.OUT/'concept'


def run():
    torch.set_num_threads(1)
    case.study.cv2.setNumThreads(1)
    plan=cp.read(cp.OUT/'plan.json')
    if plan['code']!=sha256(cp.__file__):
        raise ValueError('Training drift')
    state=cp.read(cp.OUT/'heads.json')[0]
    basis=torch.tensor(plan['axes'],dtype=torch.double)
    write_json(OUT/'plan.json',dict(script=sha256(__file__),training=sha256(cp.OUT/'plan.json'),
        heads=sha256(cp.OUT/'heads.json'),experiment=sha256(case.OUT/'plan.json'),fold=0,
        duplicate_screen='three consecutive CLIP matches above .98 against same source'))
    _,_,bank,_=cp.u.tr.fit.prepare()
    bank.update(cp.u.tr.fit.d.backgrounds())
    keys=sorted(bank)
    entries=[bank[k][0] for k in keys]
    seen={r['digest'] for r in pc.fc.sources().values()}
    embedded=F.normalize(torch.cat(entries).double())
    owners=torch.repeat_interleave(torch.arange(len(keys)),torch.tensor(list(map(len,entries))))
    encoder=None
    results=[]
    for k,path,digest,end,times in case.inventory():
        if k in keys or digest in seen:
            raise ValueError('Duplicate')
        dest=OUT/(k+'.npz')
        if not dest.exists():
            if encoder is None:
                encoder=pc.vision()
            codes=[]
            scenes=[]
            for step in case.mon.frames(path):
                if step['t']!=times[len(codes)] or step['t']>=end:
                    raise ValueError('Clock drift')
                codes.append(pc.cp.vm.am.encode(step['raw'],*encoder))
                scenes.append(step['segment'])
                if len(codes)==len(times):
                    break
            buf=io.BytesIO()
            np.savez(buf,x=np.stack(codes),scene=scenes,times=times,digest=digest)
            write_new(dest,buf.getvalue())
        with np.load(dest,allow_pickle=False) as z:
            if str(z['digest'])!=digest or z['times'].tolist()!=times:
                raise ValueError('Cache drift')
            x=torch.from_numpy(z['x'])
            scene=z['scene'].tolist()
        neighbours=[keys[i] for i in cp.u.matches(x,embedded,owners)]
        seen.add(digest)
        embedded=torch.cat([embedded,F.normalize(x.double())])
        owners=torch.cat([owners,torch.full((len(x),),len(keys))])
        keys.append(k)
        data=(*cp.features(x,times,scene,basis),times)
        alarms=cp.emit(state,data)
        lead=end-alarms[0] if alarms else None
        z=cp.predict(state,data)
        leadtime=end-torch.tensor(times,dtype=torch.double)
        def peak(mask):
            vals=z[mask&torch.isfinite(z)]
            return float(vals.max()) if len(vals) else None
        row=dict(key=k,hash=sha256(dest),digest=digest,proxy=end,neighbours=neighbours,ticks=len(times),
                 first=alarms[0] if alarms else None,status=case.study.classify(lead),lead=lead,
                 early=peak(leadtime>3),target=peak((leadtime>=1)&(leadtime<=3)))
        results.append(row)
        print(k,len(times),neighbours,row['status'],flush=True)
    if len(results)!=len(cp.read(case.OUT/'plan.json')['rows']):
        raise ValueError('Incomplete cohort')
    write_json(OUT/'report.json',results)


if __name__=='__main__':
    run()
