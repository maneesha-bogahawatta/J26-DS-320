"""Require existing visual support on the exact posture decision frame."""
from src import posture_bag as pb
from src.foundation_io import sha256,write_json,write_csv

ROOT = pb.ROOT/'confirmed'


def confirm(seq,model,signals):
    alarms = []
    for (t,x),(clock,_,_,appearance,margin) in zip(seq,signals,strict=True):
        if abs(t-clock)>1e-7:
            raise ValueError('Time mismatch')
        if (len(x) and appearance>.5 and margin>0 and pb.pr.score(model,x)>model['level']
                and (not alarms or t-alarms[-1]>=5-1e-9)):
            alarms.append(t)
    return alarms


def main():
    ref = pb.trial.cc.fusion.ROOT/'events.json'
    events = pb.read(pb.ROOT/'events.json')
    visual = {r['key']:r for r in pb.read(ref)}
    bank = pb.load({r['key'] for r in events})
    for r in events:
        k,c = r['key'],r['contact']
        model = pb.read(pb.ROOT/("fold%d.json"%r['fold']))
        seq = [(t,x) for t,x in bank[k] if c is None or t<c]
        if pb.pr.alarms(seq,model)!=r['posture'] or visual[k]['fold']!=r['fold']:
            raise ValueError(k)
        signals = [v for v in visual[k]['signals'] if c is None or v[0]<c]
        r['confirmed'] = confirm(seq,model,signals)
        r['joint_stream'] = pb.trial.union(r['confirmed'],r['crowd'])
    table = [pb.trial.first_hits(events,k) for k in ('crowd','confirmed','joint_stream')]
    write_json(ROOT/'plan.json',dict(code=sha256(__file__),visual=sha256(ref),posthoc=True))
    write_json(ROOT/'events.json',events)
    write_csv(ROOT/'summary.csv',table)
    print(table)


if __name__=='__main__':
    main()
