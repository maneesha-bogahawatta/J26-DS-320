"""Check UT transfer with frozen native, rotated and publisher CAVIAR boxes."""
from src import balanced_pair as bp, fixed_orientation as rot, dyad_model as dm
from src.foundation_io import sha256,write_json

m=bp.fm


def run():
    fit=m.json.loads((bp.OUT/'fit.json').read_text())
    baseline=m.json.loads((rot.OUT/'plan.json').read_text())
    if (baseline['pilot']!=sha256(m.BASE/'audit.json') or fit['plan']!=sha256(bp.OUT/'plan.json')
            or m.json.loads((bp.OUT/'plan.json').read_text())['code']!=sha256(bp.__file__)):
        raise ValueError('Protocol changed')
    model=bp.Density(m.sup.prepare())
    results={}
    for s in m.json.loads((m.BASE/'audit.json').read_text())['scenes']:
        k=s['scenario']
        end=s.get('fight_state_onset_s')
        path=rot.OUT/(k+'.json')
        banks=m.json.loads(path.read_text())
        xml=m.BASE/'raw'/m.XML[k]
        if sha256(xml)!=s['xml_sha256']:
            raise ValueError('Changed XML')
        gt={int(f.get('number')):m.published(f) for f in m.ET.parse(xml).getroot().findall('frame')}
        banks['publisher']=[(t,0,sorted(gt[round(t*s['fps'])].values())) for t,_,_ in banks['native']]
        scores={}
        for mode,rows in banks.items():
            if end and max(t for t,_,_ in rows)>=end:
                raise ValueError('Post-boundary data')
            tr=bp.stream(m.tracked(rows),model)
            scores[mode]={}
            for tag in bp.MODES:
                warnings=dm.emit(tr,tag,fit['levels'][tag])
                peak=max((v[tag][0] for t,v in tr if end is None or 1<=round(end-t,6)<=3),default=0.)
                scores[mode][tag]=dict(warnings=warnings,peak=peak,lead=end-warnings[0] if end and warnings else None)
        results[k]=dict(hash=sha256(path),scores=scores)
        print(k,[(mode,round(row['balanced']['peak'],3),row['balanced']['warnings'],row['empirical']['warnings'])
                 for mode,row in scores.items()])
    write_json(bp.OUT/'fixed.json',dict(script=sha256(__file__),fit=sha256(bp.OUT/'fit.json'),results=results))


if __name__=='__main__':
    run()
