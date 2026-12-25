import pytest
import torch
from src import participant_map as pm, participant_fit as fit, participant_trial as trial
from src.participant_crop import crop


def test_crop():
    x=torch.randn(2,9,18,32)
    y=crop(x,torch.tensor([[10,3],[20,6]]))
    assert torch.equal(y[0],x[0,:,3:15,10:22])
    assert torch.equal(y[1],x[1,:,6:,20:])
    with pytest.raises(ValueError):
        crop(x,torch.tensor([[21,3],[0,0]]))


def test_causal_windows():
    v=torch.randn(6,18,32,2)
    idx=torch.tensor([2,3])
    x=pm.windows(v,idx)
    v[4:]=100
    assert torch.equal(x,pm.windows(v,idx))
    assert x.shape==(2,9,18,32)
    with pytest.raises(ValueError):
        pm.windows(v,torch.tensor([1]))


def test_local_receptive_field():
    net=pm.network()
    x=torch.randn(1,9,18,32)
    z=net(x)
    assert z.shape==(1,44)
    for j,(a,b) in enumerate(pm.coordinates()):
        assert torch.allclose(net(x[:,:,b:b+12,a:a+12])[0,0],z[0,j],atol=1e-6)


def test_reflection():
    net=pm.network()
    x=torch.randn(3,9,18,32)
    assert torch.equal(x,pm.mirror(pm.mirror(x)))
    z,xy=pm.predict([net],x)
    other,uv=pm.predict([net],pm.mirror(x))
    assert torch.allclose(z,other)
    assert torch.equal(xy[:,0]+uv[:,0],torch.full((3,),20))
    assert torch.equal(xy[:,1],uv[:,1])


def test_spatial_targets():
    a,b=(0,0,40,40),(220,0,40,40)
    pair=fit.target([a,b])
    assert torch.isclose(pair.sum(),torch.tensor(1.))
    assert pair[0]>pair[1]
    assert fit.target([b])[1]>fit.target([b])[0]
    assert torch.equal(pair,fit.target([b,a]))
    with pytest.raises(ValueError):
        fit.target([])


def test_partition_guard():
    r=dict(key='a',contact=4)
    data={'a':(None,torch.tensor([1,2,3]),4,None,None)}
    trial.check(r,[],[],['a'],data)
    for splits in [(['a'],[],['a']),([],['a'],['a']),([],[],[])]:
        with pytest.raises(ValueError):
            trial.check(r,*splits,data)
    data['a'][1][-1]=4
    with pytest.raises(ValueError):
        trial.check(r,[],[],['a'],data)
