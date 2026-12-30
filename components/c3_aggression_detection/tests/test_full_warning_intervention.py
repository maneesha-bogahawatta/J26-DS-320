import cv2
import numpy as np
import pytest
from src import full_warning_intervention as fw


@pytest.mark.parametrize('rects',[[],[(15,0,40,30)],[(120,34,170,220),(159,50,40,55)],[(480,100,190,300)]])
def test_control_area(rects):
    a,b=fw.masks(rects)
    assert a.sum()==b.sum()
    assert a[:,140:500].sum()==b[:,140:500].sum()
    assert a.shape==b.shape==(360,640)


def test_loss_only():
    assert fw.classify(2,None,2,100)=='specific_loss'
    assert fw.classify(2,None,None,100)=='ambiguous'
    assert fw.classify(2,1,2,100)=='ambiguous'
    assert fw.classify(2,2,2,100)=='unchanged'
    assert fw.classify(2,2,2,0)=='no_published_region'


def test_lossless_stop(tmp_path):
    raw=tmp_path/'video.avi'
    w=cv2.VideoWriter(str(raw),cv2.VideoWriter_fourcc(*'FFV1'),25,(640,360))
    assert w.isOpened()
    for j in range(6):
        frame=np.zeros((360,640,3),np.uint8)
        frame[100:140,100:140]=100+j
        w.write(frame)
    w.release()
    paths,logs=fw.build(raw,.12,{3:[(100,100,40,40)],4:[(0,0,30,30)]},tmp_path)
    assert len(logs)==4 and logs[-1]['pixels']==1600
    for name,path in paths.items():
        video=cv2.VideoCapture(str(path))
        try:
            for j in range(4):
                ok,img=video.read()
                assert ok
                assert img[120,120,0]==(0 if j==3 and name=='participant' else 100+j)
            assert not video.read()[0]
        finally:
            video.release()
