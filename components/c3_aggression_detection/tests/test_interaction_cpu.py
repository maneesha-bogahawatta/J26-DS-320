import numpy as np

from src.interaction_cpu import interaction_features


def fixture():
    times = np.arange(6)*.4
    keypoints = np.zeros((12,17,3),np.float32)
    observed = np.ones((12,17),bool)
    boxes = []
    for n in range(6):
        for person in range(2):
            x = 20+person*(90-n*3)
            keypoints[2*n+person,:,:2] = [x,40]
            keypoints[2*n+person,[9,10],:2] = [x,20]
            boxes.append([x-15,0,x+15,100])
    arrays = dict(t=times,frame_offsets=np.arange(0,13,2),raw_keypoints=keypoints,
        observed=observed,boxes=np.array(boxes),track_ids=np.tile([1,2],6),segment_id=np.zeros(6,int))
    records = [dict(t_s=float(t),segment_id=0) for t in times]
    return arrays,records


def test_future_frames_cannot_change_earlier_features():
    arrays,records=fixture()
    indices,expected=interaction_features(arrays,records[:3])
    arrays['raw_keypoints'][6:]+=1000
    arrays['track_ids'][6:]+=20
    actual_indices,actual=interaction_features(arrays,records)
    np.testing.assert_array_equal(indices,actual_indices[:3])
    np.testing.assert_array_equal(expected,actual[:3])


def test_track_changes_and_scene_changes_reset_motion_and_history():
    arrays,records=fixture()
    arrays['track_ids'][6:]+=10
    arrays['segment_id'][4:]=1
    for r in records[4:]:
        r['segment_id']=1
    _,x=interaction_features(arrays,records)
    assert x[2,11]==1 and x[2,-1]>0
    for i in [3,4]:
        assert x[i,8]==0 and x[i,11]==0 and x[i,-1]==0


def test_hidden_wrists_never_supply_motion_and_missing_pair_abstains():
    arrays,records=fixture()
    arrays['observed'][2:4,9:11]=False
    arrays['raw_keypoints'][2:4,9:11,:2]=100000
    arrays['observed'][6:8,5:7]=False
    indices,x=interaction_features(arrays,records)
    assert 3 not in indices
    assert x[1,7]==0 and x[1,9]==0 and x[1,10]==0
    assert x[2,10]==0
    assert x[3,11]==0 and x[3,-1]==0
    assert np.isfinite(x).all()


def test_long_observation_gap_resets_history():
    arrays,records=fixture()
    _,x=interaction_features(arrays,[records[0],records[4]])
    assert x[1,11]==0 and x[1,-1]==0


def test_pair_features_are_invariant_to_person_storage_order():
    arrays,records=fixture()
    idx,x=interaction_features(arrays,records)
    order=np.arange(12).reshape(-1,2)[:,::-1].reshape(-1)
    for k in ('raw_keypoints','observed','boxes','track_ids'):
        arrays[k]=arrays[k][order]
    new_idx,new_x=interaction_features(arrays,records)
    np.testing.assert_array_equal(idx,new_idx)
    np.testing.assert_array_equal(x,new_x)
