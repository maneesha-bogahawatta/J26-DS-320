"""Read-only Re-DID coverage screen. Run from the C3 directory."""
import csv
import sys
import numpy as np
from src import dyad_features, pair_rank_trial as trial


def measure(sequence, contact):
    starts = {}
    early, target = {}, {}
    separated = False
    first_early = {}
    later_start = {}
    for tick in sequence:
        time = tick['t']
        if time > contact - 1:
            break
        starts = {pair: starts.get(pair, time) for pair in tick['pairs']}
        region = early if time < contact - 3 else target
        later_start = {p: later_start.get(p, time) for p in starts
                       if p in first_early and first_early[p] < time}
        for pair, start in starts.items():
            region[pair] = max(region.get(pair, 0.), time - start)
            if time - start >= 1.2 - 1e-8:
                if region is early:
                    first_early.setdefault(pair, time)
                elif pair in later_start and time - later_start[pair] >= 1.2 - 1e-8:
                    separated = True
    shared = early.keys() & target.keys()
    return (int(bool(target)), max(target.values(), default=0.),
            max(early.values(), default=0.),
            max((min(early[p], target[p]) for p in shared), default=0.), int(separated))


def main():
    rp = trial.rp
    events = [r for r in trial.read(rp.rc.v1.ref.u.ROOT/'results.json')
              if r['cohort'] != 'actor_only' and r['contact'] is not None]
    roots = (rp.det.OUT, trial.dr.OLD.extra.ROOT, rp.ROOT)
    files = {k: (root/(k+'.npz'), h) for root in roots
             for k,h in trial.read(root/'hashes.json').items()}
    if len(events) != 26 or len({r['key'] for r in events}) != 26:
        raise ValueError('Unexpected Re-DID roster')
    seen = set()
    with open('outputs/first_contact_annotations_v2/redid_publisher_sources.csv',
              encoding='utf-8-sig') as f:
        published = {r['source']: float(r['first_contact_s']) for r in csv.DictReader(f)
                     if r['first_contact_s']}
    sources = {r['key']: r['digest'] for r in trial.read(rp.det.OUT/'sources.json')['sources']}
    sf = rp.det.sf
    rgb = trial.read(sf.ROOT/'hashes.json')
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['source','contact_s','any_pair','target_s','earlier_s','shared_id_s','separated','rgb_separated'])
    for r in sorted(events, key=lambda x: x['key']):
        path, digest = files[r['key']]
        if abs(published[r['key']] - r['contact']) > 1e-8:
            raise ValueError('Contact mismatch')
        if trial.sha256(path) != digest:
            raise ValueError(path)
        with np.load(path, allow_pickle=False) as z:
            if (str(z['weights']) != rp.det.SHA or str(z['digest']) in seen
                    or str(z['digest']) != sources[r['key']]):
                raise ValueError(path)
            seen.add(str(z['digest']))
            values = measure(dyad_features.sequence(z), r['contact'])
        image_file = sf.ROOT/(r['key']+'.npz')
        if trial.sha256(image_file) != rgb[r['key']]:
            raise ValueError(image_file)
        with np.load(image_file, allow_pickle=False) as z:
            times = z['idx']/float(z['fps'])
            if (str(z['source']) != sources[r['key']] or str(z['model']) != sf.HASHES['vision']
                    or len(z['x']) != len(times) or not np.isfinite(z['x']).all()
                    or np.any(np.diff(times) <= 0)):
                raise ValueError(image_file)
            # Clock availability only. A gap resets the candidate run.
            segments = np.cumsum(np.r_[False, np.diff(times) > .65])
            ticks = ({'t': t, 'pairs': [segment]} for t,segment in zip(times,segments))
            available = measure(ticks, r['contact'])[-1]
        writer.writerow([r['key'], r['contact'], *values, available])


if __name__ == '__main__':
    main()
