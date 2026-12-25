"""Offline attribution of future interactions. Never pass these targets into a streaming scorer."""
from collections import Counter
import numpy as np
from src import dyad_features as df, dyad_inputs as inp
from src.foundation_io import sha256

PHYSICAL={2,4,5}


def assign(frame,region):
    """Track pair most consistent with the UT activity rectangle during the action."""
    candidates=[]
    lo,hi=region[:2],region[2:]
    for pair in frame['pairs']:
        a,b=[frame['boxes'][i] for i in pair]
        if not all(np.all((p[:2]+p[2:4])*.5>=lo) and np.all((p[:2]+p[2:4])*.5<=hi) for p in (a,b)):
            continue
        left=np.minimum(a[:2],b[:2])
        right=np.maximum(a[2:4],b[2:4])
        inter=np.maximum(0,np.minimum(right,hi)-np.maximum(left,lo)).prod()
        iou=inter/max(1.,(hi-lo).prod()+(right-left).prod()-inter)
        candidates.append((float(iou*np.sqrt(a[4]*b[4])),pair))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    if candidates[0][0]<.15 or len(candidates)>1 and candidates[0][0]-candidates[1][0]<.04:
        return None
    return candidates[0]


def targets(frames,events,fps):
    # Use at most the first 1.2 s of an activity to attribute it. A track ID
    # that disappears prior to the activity cannot claim a future association.
    links={}
    for e in events:
        votes=Counter()
        for frame in frames:
            n=round(frame['t']*fps)
            if e['start']<=n<=min(e['end'],e['start']+1.2*fps):
                sel=assign(frame,np.array(e['box']))
                if sel:
                    votes[sel[1]]+=sel[0]
        if votes:
            links[e['uid']]=votes.most_common(1)[0][0]
    rows=[]
    for j,frame in enumerate(frames):
        t=frame['t']
        # Do not define a new precursor target while any labeled action is ongoing.
        if t+3>frames[-1]['t'] or any(e['start']/fps-1<t<=e['end']/fps for e in events):
            continue
        ahead=[e for e in events if 1<=e['start']/fps-t<=3]
        linked={links[e['uid']]:int(e['action'] in PHYSICAL) for e in ahead if e['uid'] in links
                and links[e['uid']] in frame['pairs']}
        if len(linked)!=len(ahead):
            continue
        for pair,(x,n) in frame['pairs'].items():
            if not n:
                continue
            # Physical, social, currently out of scope, or a competing pair.
            kind=('physical' if linked[pair] else 'social') if pair in linked else ('other' if ahead else 'quiet')
            rows.append(dict(j=j,pair=pair,kind=kind,x=x))
    return rows,links


def prepare():
    events=inp.iv.workbook()
    hashes=inp.read(inp.UT/'hashes.json')
    result={}
    for key,h in hashes.items():
        p=inp.UT/(key+'.npz')
        if sha256(p)!=h:
            raise ValueError('Detection drift')
        with np.load(p,allow_pickle=False) as z:
            seq=df.sequence(z)
            fps=float(z['fps'])
        acts=[e for e in events if e['key']==key]
        rows,links=targets(seq,acts,fps)
        first=min(e['start'] for e in acts if e['action'] in PHYSICAL)/fps
        result[key]=dict(rows=rows,frames=seq,scene=acts[0]['scene'],first=first,links=len(links),events=len(acts))
    if len(result)!=20:
        raise ValueError('Missing sequence')
    return result
