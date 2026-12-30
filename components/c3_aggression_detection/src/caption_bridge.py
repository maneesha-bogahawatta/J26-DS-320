"""Use time-ordered UCA text only for offline supervision of an image-space direction."""
from pathlib import Path
import re
import torch
import numpy as np
from torch.nn import functional as F
from src import semantic_pilot as old, audit_uca_release as uca
from src.foundation_io import sha256,write_json,write_csv

OUT=Path('outputs/caption_bridge_v1')
SOURCE=Path('outputs/early_warning_evidence_audit_v1/UCFCrime_Train.json')
ACTION=re.compile(r'\b(?:fight|punch|kick|slap|attack|hit|beat|push|shov|strik|brawl|wrestl|smash|throw|struggl|assault|knock|chok|stabb|stab|struck|threw|fought|kill|drag|grab)\w*\b',re.I)
EXCLUDE=re.compile(r'\b(?:gun\w*|weapon\w*|shoot\w*|shot\w*|rifle\w*|knife|knives|pistol\w*|blood\w*|injur\w*|unconscious|corpse|victim\w*|robber\w*|attacker\w*|assailant\w*|police\w*|later|afterward\w*|will|about to)\b',re.I)


def candidates(source,v):
    rows=[(float(a),float(b),j,s.strip()) for j,((a,b),s) in enumerate(zip(v['timestamps'],v['sentences'],strict=True))]
    if any(not 0<=a<b<=v['duration'] for a,b,_,_ in rows):
        return []
    onset=min((a for a,b,j,s in rows if ACTION.search(s)),default=None)
    if source.startswith('Normal_Videos'):
        if onset is not None:
            return []
        tag='normal'
    elif source.startswith(('Fighting','Assault','Abuse')) and onset is not None and onset>=3:
        tag='prior'
    else:
        return []
    if any(EXCLUDE.search(s) for a,b,j,s in rows if onset is None or a<=onset):
        return []
    allowed=[(a,b,j,s) for a,b,j,s in rows if len(s.split())>=4 and not ACTION.search(s)
             and (onset is None or (a<=onset-1 and onset-3<b<=onset))]
    if not allowed:
        return []
    a,b,j,s=max(allowed,key=lambda x:x[1]) if tag=='prior' else allowed[len(allowed)//2]
    return [dict(source=source,tag=tag,start=a,end=b,index=j,boundary=onset,
                 status='provisional_caption_proxy',text=s)]


def encode(rows):
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(old.WEIGHTS/'tokenizer.json'))
    model=old.session('text')
    codes=[]
    for r in rows:
        ids=tokenizer.encode(r['text']).ids
        if len(ids)>77 or ids[0]!=49406 or ids[-1]!=49407:
            raise ValueError('Caption tokens')
        y=model.run(None,{'input_ids':np.array([ids],dtype=np.int64)})[0]
        codes.append(torch.from_numpy(y[0]).double())
    return F.normalize(torch.stack(codes))


def learn(p,n):
    if min(len(p),len(n))<3 or not torch.isfinite(torch.cat((p,n))).all():
        raise ValueError('Insufficient caption bank')
    # Penalize the three nearest different normal sources for each precursor.
    near=n[(p@n.T).topk(3,dim=1).indices].mean(1)
    delta=p-near
    gram=delta@delta.T
    w=delta.T@torch.linalg.solve(gram+torch.eye(len(p),dtype=p.dtype),p.new_ones(len(p)))
    return F.normalize(w,dim=0)


def run():
    torch.set_num_threads(1)
    audit=uca.inventory(SOURCE.read_bytes())
    data=old.raw.read(SOURCE)
    rows=[r for k,v in sorted(data.items()) for r in candidates(k,v)]
    if len(set(r['source'] for r in rows))!=len(rows):
        raise ValueError('Source weighting')
    z=encode(rows)
    pos=torch.tensor([r['tag']=='prior' for r in rows])
    p,n=z[pos],z[~pos]
    model=learn(p,n)
    plain=F.normalize(p.mean(0)-n.mean(0),dim=0)
    prompts=F.normalize(old.axes().mean(0),dim=0)
    write_csv(OUT/'sources.csv',[{k:v for k,v in r.items() if k!='text'} for r in rows])
    write_json(OUT/'axes.json',dict(code=sha256(__file__),uca=audit['sha256'],weights=old.HASHES,
        tokenizer=sha256(old.WEIGHTS/'tokenizer.json'),positive=len(p),negative=len(n),
        axes=dict(matched=model.tolist(),centroid=plain.tolist(),prompts=prompts.tolist())))
    print(len(p),len(n),flush=True)


if __name__=='__main__':
    run()
