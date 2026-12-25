"""Retain full recording counts and exclude invalid annotation clocks from interval reporting."""
from src import dance_challenge as dc


def run():
    plan=dc.schedule()
    if plan!=dc.ctrl.d.read(dc.ROOT/'plan.json'):
        raise ValueError('Frozen plan changed')
    dc.write_json(dc.ROOT/'exception_policy.json',dict(code=dc.sha256(__file__),
           policy='Preserve full exposure. Omit whole video from secondary interval metric if interval extends outside recording.'))
    seen={x['digest'] for x in dc.ctrl.d.read(dc.vm.am.sf.ROOT/'frames.json')}
    seen.update(dc.sha256(dc.fetch.ROOT/f'dancing_{i:03d}_small.avi') for i in range(1,5))
    full=[]
    valid=[]
    for row in plan['rows']:
        cap=dc.cv2.VideoCapture(str(dc.fetch.ROOT/(row['key']+'.avi')))
        n=int(cap.get(7))
        cap.release()
        if n<=0:
            raise ValueError('Bad duration')
        try:
            dc.union_mask(row['intervals'],n)
            ok=True
        except ValueError:
            ok=False
        item=dc.evaluate(row if ok else dict(row,intervals=[]),plan,seen)
        if ok:
            valid.append(item)
        else:
            item.update(inside=None,annotated=None)
        full.append(item)
        print('CHECK',item,flush=True)
    dc.write_csv(dc.ROOT/'full.csv',full)
    overall=dc.report(valid)
    totals={k:sum(x[k] for x in full) for k in full[0] if k not in ('key','inside','annotated')}
    totals.update(recordings=len(full),affected=sum(r['warnings']>0 for r in full),
                  rate=totals['warnings']*3600/totals['seconds'])
    result=dict(full=totals,aligned=overall,excluded_intervals=[r['key'] for r in full if r['inside'] is None])
    dc.write_json(dc.ROOT/'full_summary.json',result)
    print(result)


if __name__=='__main__':
    run()
