from types import SimpleNamespace
import pytest
import torch
from src import contrast_player as p


@pytest.mark.parametrize('end',[3,5,8,12])
def test_stream_matches_offline(end):
    x=torch.randn(19,512,generator=torch.Generator().manual_seed(25))
    w=x[-1].double()
    times=list(range(len(x)))
    scenes=[0]*4+[1]*15
    expected=p.n.query(x,times,scenes,end)@w-.2
    start=4 if end>=4 else 0
    assert p.margin(x[start:end+1],w,.2)==pytest.approx(float(expected))


def test_corrupt_motion_fails():
    with pytest.raises(ValueError):
        p.margin(torch.ones(8,512),torch.full((512,),float('nan'),dtype=torch.double),0)


def test_excluded_before_inference(tmp_path):
    path=tmp_path/'recording'
    path.write_bytes(b'test')
    with pytest.raises(ValueError,match='locked'):
        p.play(SimpleNamespace(excluded={p.sha256(path)}),path,tmp_path/'output')


def test_consumer_closes_stream(tmp_path,monkeypatch):
    path=tmp_path/'input'
    path.write_bytes(b'test')
    player=SimpleNamespace(excluded=set(),fold=0,actor=path,forecast=path)
    closed=[]
    def fake(*args):
        try:
            yield dict(t=0,warning=False)
            raise AssertionError('Read too far')
        finally:
            closed.append(True)
    monkeypatch.setattr(p,'stream',fake)
    monkeypatch.setattr(p,'load_head',lambda _: (None,None,'fixture'))
    p.play(player,path,tmp_path/'audit',stop=lambda t:t==0)
    assert closed and p.n.read(tmp_path/'audit'/'receipt.json')['limited']
    with pytest.raises(FileExistsError):
        p.play(player,path,tmp_path/'audit')


def test_parity_rejects_backdating_or_bad_scores():
    from src.contrast_parity import check
    proposal=dict(t='1',proposal='True',accepted='True',warning='False',margin='.1')
    confirm=dict(t='1.4',proposal='False',warning='True')
    expected=[dict(proposal='1',alert='1.4',expanded='.1')]
    assert check([proposal,confirm],expected,3)==0
    with pytest.raises(ValueError):
        check([dict(proposal,warning='True')],expected,3)
    with pytest.raises(ValueError):
        check([dict(proposal,margin='nan'),confirm],expected,3)
