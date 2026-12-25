import pytest
from src import single_pass_delivery as trial
from src import single_pass_player as s


@pytest.mark.parametrize('fps',[8,12,15,23.976,25,29,29.97,30,59.94,240])
def test_staggered_matches_real_sampler(fps):
    target=0.
    last=None
    for i in range(int(30*fps)):
        t=i/fps
        if t+1e-9<target:
            continue
        while target<=t+1e-9:
            target+=1/15
        if last is not None:
            if t-last/fps<.4-1e-8:
                continue
            observed=next(j for j in range(i,last,-1) if j/fps<=t-.2+1e-9)
            assert last<observed<i
            assert s.offset_id(i,fps)==observed
            assert s.next_offset(last,fps)==observed
        last=i


def test_decision_comparison():
    a=dict(t='1',elapsed='1.3',branch='',score='0.4')
    b=dict(a,elapsed='1.1',ahead='True')
    assert trial.compare([a],[b])['exact']
    assert not trial.compare([a],[dict(b,branch='motion')])['exact']
    assert not trial.compare([a],[b,b])['exact']
    assert not trial.compare([a],[dict(b,score='0.5')])['exact']
