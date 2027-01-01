"""Pre-onset full-prefix replay on matched UCF proxies, fixed fold zero."""
import sys
import cv2
import torch
from src import va30_fresh as fresh, ut_player_trial as ut
from src.foundation_io import read_csv

a=fresh.a


def groups(external):
    if external:
        rows=fresh.roster()
        if rows!=a.read(fresh.OUT/'plan.json')['rows']:
            raise ValueError('Plan drift')
        for r in rows:
            receipt=fresh.fetch.fetch(r) if (a.ROOT/(r['source']+'.json')).exists() else None
            if not receipt:
                raise ValueError('Missing input')
            yield dict(r,key=r['source'],digest=receipt['sha256'])
    else:
        for r in a.audit():
            if r['reason']=='eligible':
                yield r


def classify(lead):
    if lead is None:
        return 'silent'
    return 'premature' if lead>3 else 'timely' if lead>=1 else 'late'


def run(external):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rows=list(groups(external))
    if len(rows)!=3:
        raise ValueError('Roster')
    player=ut.sp.Player(0)
    root=a.OUT/('external' if external else 'overlap')/'player'
    a.write_json(root/'protocol.json',dict(script=a.sha256(__file__),hashes=player.hashes,
        rows=rows,fold=0,endpoint='pre-onset video clock and elapsed first warning, sound off'))
    summary=[]
    for r in rows:
        k=r['key']
        path=a.ROOT/(k+'.mp4')
        folder=root/k
        cap=cv2.VideoCapture(str(path))
        fps,n=cap.get(5),int(cap.get(7))
        cap.release()
        if fps!=r['fps'] or abs(n-r.get('frames',n))>1 or a.sha256(path)!=r['digest'] or r['digest'] in player.primary.excluded:
            raise ValueError('Media mismatch '+k)
        end=min(r['onset'],r.get('caption',r['onset']))
        clock=ut.ticks(fps,end)
        if not (folder/'receipt.json').exists():
            print(k,end,flush=True)
            player.play(path,folder,stop=lambda t:t>=clock[-1])
        saved=a.read(folder/'receipt.json')
        trace=read_csv(folder/'trace.csv')
        last=saved['last']
        if (saved['video']!=r['digest'] or saved['hashes']!=player.hashes or saved['fold']!=0 or
            a.sha256(folder/'trace.csv')!=saved['trace'] or any(q['branch'] for q in trace[:-1]) or
            [float(q['t']) for q in trace]!=clock[:len(trace)] or not last['branch'] and last['t']!=clock[-1]):
            raise ValueError('Incomplete replay')
        item=dict(key=k,observations=len(trace),last=last['t'],elapsed=last['elapsed'],branch=last['branch'])
        for name in ('onset','caption'):
            if name not in r:
                continue
            for field in ('t','elapsed'):
                lead=r[name]-last[field] if last['branch'] else None
                item[name+'_'+field]=classify(lead)
                item[name+'_'+field+'_lead']=lead
        print(item,flush=True)
        summary.append(item)
    a.write_json(root/'summary.json',summary)


if __name__=='__main__':
    run('--external' in sys.argv)
