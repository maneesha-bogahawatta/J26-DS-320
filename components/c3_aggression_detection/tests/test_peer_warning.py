import pytest
import torch
from src import peer_warning as p, peer_filter as f


def stream():
    torch.manual_seed(13)
    x=torch.randn(40,9,dtype=torch.double)
    proto={k:p.blocks(pack(x)[0][k+5:k+6])[0] for k in range(6)}
    return x,proto


def pack(x,cut=0):
    return f.tr.features(x,[int(i>=cut) for i in range(len(x))],[i*.4 for i in range(len(x))])


def test_prefix_and_limited_history():
    x,proto=stream()
    u,v=p.features(pack(x),proto)
    for i in (6,10,21,31,38):
        a,b=p.features(pack(x[max(0,i-23):i+1]),proto)
        torch.testing.assert_close(u[i-1:i+1],a[-2:])
        torch.testing.assert_close(v[i-1:i+1],b[-2:])


def test_exclusion():
    x,proto=stream()
    a=p.features(pack(x),proto,2)
    proto[2]=torch.full_like(proto[2],float('nan'))
    b=p.features(pack(x),proto,2)
    torch.testing.assert_close(a,b)


def test_shot_boundaries():
    x,proto=stream()
    a,v=p.features(pack(x,20),proto)
    b,w=p.features(pack(x[20:]),proto)
    torch.testing.assert_close(a[20:],b)
    torch.testing.assert_close(v[20:],w)
    assert not v[20:25].any()


def test_wrong_order_penalty():
    z=torch.zeros(3)
    assert p.objective(z,z+1,z,True)>p.objective(z,z-1,z,True)
    assert p.objective(z,z+1,z,False)==p.objective(z,z-1,z,False)


def test_contact_guard():
    with pytest.raises(ValueError):
        p.masks([1,2],2)
    earlier,window=p.masks([.5,1,2,3,3.2],4)
    assert earlier.tolist()==[True,False,False,False,False]
    assert window.tolist()==[False,True,True,True,False]


def test_equal_source_weights():
    assert f.lower_tail([torch.ones(1),torch.full((100,),2.)])==1.
    with pytest.raises(ValueError):
        f.lower_tail([torch.zeros(1)])
    with pytest.raises(ValueError):
        f.lower_tail([torch.ones(1),torch.tensor([torch.nan])])
