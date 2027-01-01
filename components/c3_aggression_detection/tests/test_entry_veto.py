import numpy as np
import pytest
from src import entry_veto as veto
from src.veto_monitor import Ring


def test_motion_veto_abstains_and_needs_transition():
    assert not veto.accept(True,{})
    assert not veto.accept(False,{'burst':False})
    assert not veto.accept(True,{'burst':True})
    assert veto.accept(True,{'burst':False})


def test_cooldown_after_veto():
    info = []
    for t,value in [(1,20),(2,2),(4,2),(7,2)]:
        seq = [2]*32+[value]*8
        info.append(dict(t=t,series=seq,stats=veto.b.evidence(seq),transition=True))
    assert veto.replay(info)==[2,7]
    with pytest.raises(ValueError):
        veto.replay(info[::-1])


def test_ring_bounded_and_prefix_only():
    ring = Ring()
    image = np.random.default_rng(10).integers(0,256,(198,352,3),dtype=np.uint8)
    for i in range(100):
        ring.add(i,16,image)
    assert len(ring.history)<=82
    assert ring.stats(99/16)['peak']==0
    with pytest.raises(KeyError):
        ring.stats(100/16)


def test_ring_and_sparse_agree(tmp_path):
    import cv2
    path = tmp_path/'sample.avi'
    video = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),16,(352,198))
    assert video.isOpened()
    image = np.random.default_rng(11).integers(0,256,(198,352,3),dtype=np.uint8)
    for i in range(100):
        f = image.copy()
        f[:80,:70] = np.roll(f[:80,:70],i,axis=1)
        video.write(f)
    video.release()
    ring = Ring()
    for i,f in veto.b.em.tr.ind.ec.view.frames(path,range(100)):
        ring.add(i,16,f)
    t = 99/16
    result = veto.b.extract(path,veto.sha256(path),0.,[t])
    assert ring.stats(t)==veto.b.evidence(result[t])
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert ring.stats(t,pool)==veto.b.evidence(result[t])
