"""Descriptive comparisons only. Never choose a threshold from this XD test sample."""
from src import xd_sound_trial as st
from src.foundation_io import write_csv,write_json,sha256


def compare(a,b):
    return dict(higher=sum(x>y for x,y in zip(a,b,strict=True)),
                equal=sum(x==y for x,y in zip(a,b,strict=True)),
                lower=sum(x<y for x,y in zip(a,b,strict=True)))


def peak(seq,end,start=False):
    vals=[r['scores'] for r in seq if r['scores'] is not None and
          (3<end-r['t']<=5 if start else 1<=end-r['t']<=3)]
    if not vals:
        raise ValueError('Missing audio region')
    return max(max(v[k] for k in ('Screaming','Yell','Shout')) for v in vals)


def run():
    root=st.ROOT
    source=st.aw.ROOT/'plan.json'
    inputs=st.read(source)['rows']
    stamps={}
    paired=[]
    maximum=[]
    for r in inputs:
        k=r['key']
        path=root/(k+'.json')
        seq=st.read(path)
        stamps[k]=sha256(path)
        if [v['t'] for v in seq]!=list(st.clock(r['stop'])):
            raise ValueError('Clock drift')
        high=peak(seq,r['stop'])
        early=peak(seq,r['stop'],True)
        maximum.append(max(st.strength(v['scores']) for v in seq if v['scores'] is not None))
        paired.append(dict(pair=r['pair'],key=k,positive=r['onset'] is not None,target=high,prior=early))
    pos=[r for r in paired if r['positive']]
    neg=[r for r in paired if not r['positive']]
    if not (len(pos)==len(neg)==22 and [r['pair'] for r in pos]==[r['pair'] for r in neg]):
        raise ValueError('Unexpected matches')
    a=[r['target'] for r in pos]
    result=dict(within=compare(a,[r['prior'] for r in pos]),matched=compare(a,[r['target'] for r in neg]),
                max_target=max(a),max_overall=max(maximum),threshold_pass=sum(x>=.35 for x in maximum))
    write_json(root/'timing.json',dict(result=result,inputs=stamps,code=sha256(__file__)))
    write_csv(root/'peaks.csv',paired)
    print(result)


if __name__=='__main__':
    run()
