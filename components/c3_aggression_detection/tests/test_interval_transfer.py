from pathlib import Path
import json
import pytest
import torch
from src import forecast_pilot as fp
from src.interval_transfer import first_loss, event_margin, representation, score, DEFAULT


def test_future_input_does_not_rewrite_earlier_features():
    g=torch.Generator().manual_seed(117)
    x=torch.randn(20,17,generator=g,dtype=torch.double)
    y=x.clone()
    y[9:]+=50
    fore=fp.fit_future({'other':fp.dynamics(x.roll(3,0))},['other'])
    torch.testing.assert_close(representation(x)[:9],representation(y)[:9])
    torch.testing.assert_close(fp.transform(fp.dynamics(x),fore)[:9],fp.transform(fp.dynamics(y),fore)[:9])


def test_interval_probability_exact():
    p=torch.tensor([[.1,.2,.3,.4,.9]],dtype=torch.double)
    t=torch.tensor([[False,False,True,True,False]])
    e=torch.tensor([[True,True,False,False,False]])
    got=first_loss(torch.logit(p),e,t)
    assert (-got).exp().item()==pytest.approx(.9*.8*(1-.7*.6))


def test_margin_ignores_padding():
    x=torch.arange(8,dtype=torch.double)[None,:]
    y=x.clone()
    y[:,6:]+=100
    t=torch.tensor([[False]*4+[True]*2+[False]*2])
    e=torch.tensor([[True]*4+[False]*4])
    torch.testing.assert_close(event_margin(x,e,t),event_margin(y,e,t))


def test_source_guard():
    with pytest.raises(ValueError,match='overlap'):
        score({}, {}, ['same'], dict(train=['same']))


@pytest.mark.parametrize('variant',['transfer','normal','margin'])
def test_frozen_results(variant):
    folder=Path('outputs')/f'interval_{variant}_20261219'
    if not (folder/'comparison.json').exists():
        pytest.skip('Local CPU results required')
    result=json.loads((folder/'comparison.json').read_text())
    plan=json.loads((folder/'plan.json').read_text())
    extra=plan.get('extra_dev',[]) if variant=='transfer' else plan['extra_dev']
    assert len(extra)==(0 if variant=='transfer' else 7)
    assert len(plan['aux'])==(32 if variant=='transfer' else 55)
    for name,rows in result['records'].items():
        assert len(rows)==len(set(r['source'] for r in rows))==44
        hits=0
        for r in rows:
            fit,dev,held,control=plan['folds'][r['fold']]
            assert r['source'] not in fit+dev+plan['aux']+extra
            assert r['source'] in held+control
            if r['contact_s'] is not None and r['warnings']:
                hits+=int(1<=r['contact_s']-r['warnings'][0]<=3)
        assert hits==result['summary'][name]['timely']
        assert sum(len(r['warnings']) for r in rows if r['contact_s'] is None)==result['summary'][name]['false_alarms']
