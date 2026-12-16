"""Offline clip-level analysis of the published UK gaze study, without alarm metrics."""
import json
import sys
from pathlib import Path
import numpy as np
from src.foundation_io import sha256,write_json

BASE=Path('data/uk_osf_64am8')
OUT=Path('outputs/uk_gaze_20261216')


def read(name, variable):
    from scipy.io import loadmat
    manifest=json.loads((BASE/'manifest.json').read_text())
    entry,=[a for a in manifest if Path(a['path']).name==name]
    path=BASE/entry['path']
    if sha256(path)!=entry['sha256']:
        raise ValueError(name)
    return loadmat(path,variable_names=[variable])[variable]


def saliency():
    raw=read('Saliency_feature_sequence400_CCTV.mat','result_seq11')
    if raw.shape!=(756,11,400) or not np.isfinite(raw).all():
        raise ValueError('Invalid saliency data')
    keys=np.array([(g,s,c,v) for g,n in [(1,11),(2,10)] for s in range(1,n+1)
                   for c in range(1,5) for v in range(1,10)])
    if not np.all(raw[:,:4]==keys[:,:,None]):
        raise ValueError('Unexpected trial ordering')
    x=raw[:,5:,:]
    # Check the two saliency file orders using the authors' ISC script.
    z=(x-x.mean((0,2),keepdims=True))/x.std((0,2),ddof=1,keepdims=True)
    z=z.reshape(21,36,6,400).transpose(0,1,3,2).reshape(21,36,2400)
    other=read('Saliency_feature_CCTV.mat','feature_reshape_long')
    np.testing.assert_allclose(z[:,np.r_[9:18,0:9,27:36,18:27]],other.transpose(0,2,1),atol=1e-8)
    return x.reshape(21,36,6,400).mean(axis=0).transpose(0,2,1)


def alexnet():
    raw=read('DCNN_FC7_feature.mat','fea_fc7_all')
    if raw.shape!=(21,4096,40,36):
        raise ValueError('Unexpected FC7 dimensions')
    # DCNN_ISC_CCTV.m uses positions 10 to 18 (MATLAB, one based).
    return raw.mean(axis=0,dtype=np.float64).transpose(2,1,0)


def clip_check(x):
    if x.ndim!=3 or len(x)!=36 or not np.isfinite(x).all():
        raise ValueError('Require 36 complete clips')
    features=np.hstack([x.mean(1),x.std(1)])
    labels=np.repeat([0,1,0,0],9)
    pred=np.full(36,-1)
    for i in range(9):
        held=np.arange(36)%9==i
        train=features[~held]
        z=(features-train.mean(0))/np.maximum(train.std(0),1e-8)
        z/=np.sqrt(z.shape[1])
        a=z[~held]
        weights=np.linalg.solve(a@a.T+np.eye(len(a)),labels[~held]-.25)
        pred[held]=(z[held]@a.T@weights>=0).astype(int)
    tn,fp,fn,tp=map(int,np.bincount(2*labels+pred,minlength=4))
    return dict(clips=36,folds=9,tp=tp,tn=tn,fp=fp,fn=fn,accuracy=(tn+tp)/36,
                balanced_accuracy=(tp/9+tn/27)/2,majority_accuracy=27/36,
                first_warning_recall=None,false_alarms_per_hour=None,
                scope='Retrospective gaze-conditioned clip classification only')


if __name__=='__main__':
    sys.path.insert(0,'data/phase1_work/testdeps')
    OUT.mkdir(exist_ok=True,parents=True)
    for name in sys.argv[1:]:
        values={'saliency':saliency,'alexnet':alexnet}[name]()
        result=clip_check(values)
        write_json(OUT/(name+'.json'),result)
        print(name,result)
