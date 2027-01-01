"""Recount the recorded UT/CAVIAR pilot. Requires local study artifacts."""
import json
from pathlib import Path
import pytest

root=Path('outputs/ut_transfer_20261218')
pytestmark=pytest.mark.skipif(not (root/'comparison.json').exists(),reason='Local UT pilot required')


@pytest.mark.parametrize('model',['Bus','V1'])
def test_recount(model):
    result=json.loads((root/'comparison.json').read_text())
    summary=result['summary'][model]
    rows=[r for r in result['rows'] if r['model']==model]
    assert len(rows)==len({r['source'] for r in rows})==20
    assert all(all(0<=t<r['action_s'] for t in r['warnings']) for r in rows)
    hits=sum(bool(r['warnings']) and 1<=r['action_s']-min(r['warnings'])<=3 for r in rows)
    assert hits==summary['first'].get('timely',0)
    assert summary['premature_count']==sum(t<r['action_s']-3 for r in rows for t in r['warnings'])
    assert summary['verified_recall'] is None
    assert summary['walk_seconds']==pytest.approx((611+1055+1379)/25)
    assert summary['control_fah']==pytest.approx(sum(map(len,summary['walk_times'].values()))*3600/121.8)


def test_same_sources():
    result=json.loads((root/'comparison.json').read_text())
    assert len({(r['action_s'],r['source']) for r in result['rows']})==20
    sources=[]
    for folder in ('1','2','controls'):
        contexts=json.loads((root/folder/'inputs/benchmark.json').read_text())['contexts']
        sources.extend(c['source_sha256'] for c in contexts)
        assert all(r['t_s']<c['end'] for c in contexts for r in c['records'])
    assert len(set(sources))==len(sources)==23


def test_archived_bus_bound():
    import torch
    from src.foundation_io import sha256
    path=Path('outputs/bus_20261218/prefix.pt')
    assert sha256(path)==json.loads((root/'comparison.json').read_text())['bus']
    s=torch.load(path,map_location='cpu',weights_only=True)['state']
    w=s['w']/s['std']
    bias=s['b']-s['mean']@w
    # Repeated single observation: mean=min=max, spread and changes zero.
    upper=torch.tensor([3.,3.,4.,1.])
    bound=torch.sigmoid(bias+((w[:4]+w[8:12]+w[12:16]).clamp(min=0)*upper).sum())
    assert bound.item()<.0054
