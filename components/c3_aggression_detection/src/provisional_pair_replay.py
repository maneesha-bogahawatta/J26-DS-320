"""Offline paired evaluation. Keep short histories and weak endpoints separate."""
import json
from pathlib import Path

import torch
from src import redid_rgb_contact_pilot as p
from src.audit_first_alarm import timing
from src.vjepa_contact_probe import LinearReadout


def read(path):
    return json.loads(path.read_text())


def run(out, fresh, candidate='v2', restore=None, added=(), transform=None):
    reference = read(p.EMBEDDINGS/'encoding.json')
    report = {}
    for version in ('v1', candidate):
        root = Path('outputs/provisional_cpu_trial_' + version)
        data = read(root/'results.json')
        old = [r for f in data['full_replays'].values() for r in f['candidate']['sources']]
        ids = set(data['fit_ids'] + data['dev_ids'] + read(root/'provisional.json')['source_ids'])
        if ids.intersection(r['source'] for r in old):
            raise ValueError('Original replay contains training or development sources')
        if version == 'v1':
            initial = data
        elif (initial['fit_ids'] + list(added) != data['fit_ids'] or initial['dev_ids'] != data['dev_ids']
              or {k:v['manifest_sha256'] for k,v in initial['full_replays'].items()} !=
                 {k:v['manifest_sha256'] for k,v in data['full_replays'].items()}):
            raise ValueError('Unpaired experiment')
        ids.update(r['source'] for r in old)
        weights = root/'experimental_head.pt'
        model = torch.load(weights, map_location='cpu', weights_only=True)
        if model['fit_ids'] != data['fit_ids'] or model['dev_ids'] != data['dev_ids']:
            raise ValueError('Checkpoint split mismatch')
        if version != 'v1' and restore is not None:
            head = restore(model)
        else:
            head = LinearReadout(model['state']['mean'].numel()).eval()
        head.load_state_dict(model['state'])
        result = dict(original=timing(old), checkpoint_sha256=p.sha256(weights))
        for name, folder in [('short', Path('outputs/whole_recording_coldstart_v1')), ('weak', fresh)]:
            manifest = folder/'inputs/benchmark.json'
            contexts = read(manifest)['contexts']
            enc = read(folder/'features/encoding.json')
            if enc['input_manifest_sha256'] != p.sha256(manifest) or any(
                    enc[k] != reference[k] for k in ('weights_sha256','model','crop_size','algorithm','upstream_rev')):
                raise ValueError('Incompatible embeddings')
            sources = {c['video_id'] for c in contexts}
            if (len(sources) != len(contexts) or ids & sources or
                    sources != set(read(folder/'plan.json')['source_ids'])):
                raise ValueError('Duplicate or previously used source')
            ids.update(sources)
            if name == 'short':
                endpoints = {r['source']:r['contact_s'] for r in read(folder/'results.json')['current_stgcn']['sources']}
            else:
                validation = {r['video_id']:r for r in p.load_locked(p.LOCKED) if r['split']=='val'}
                endpoints = {}
                for key in sources:
                    intervals = json.loads(validation[key]['intervals'])
                    endpoints[key] = intervals[0][0] if intervals else None
                if sum(t is not None for t in endpoints.values()) != 1:
                    raise ValueError('Expected one weak onset')
            labels = {k:dict(contact_s=endpoints[k], kind=name, frame_interval_s=0.) for k in sources}
            def loader(c,d,r):
                result = p.features_for(c,d,r,pose=False)
                return transform(c,*result) if transform and version != 'v1' else result
            scores = p.forecasts(contexts, head, folder/'features', enc,feature_loader=loader)
            replay, _ = p.replay(contexts, scores, labels, model['threshold'], scene_identity=True)
            result[name] = dict(summary=timing(replay['sources']), first=p.first_warning_audit(replay),
                                sources=replay['sources'])
        report[version] = result
        print(version, result['original']['counts'])
        for k in ('short', 'weak'):
            print(k, result[k]['first'], result[k]['summary']['control_seconds'],
                  result[k]['summary']['counts'])
    with out.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    torch.set_num_threads(4)
    run(Path('outputs/provisional_cpu_trial_v2/paired.json'), Path('outputs/fresh_proxy_trial_v2'))
