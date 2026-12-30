import numpy as np
from src import fixed_pair_memory as m
from src.fixed_foreground import dense
from src.fixed_orientation import clockwise


def test_one_vote_per_recording():
    rows=[dict(x=np.zeros(30),kind='physical')]*100
    data={'one':dict(rows=rows)}
    for k in range(4):
        data[str(k)]=dict(rows=[dict(x=np.ones(30),kind='quiet')])
    assert m.Memory(data).vote(np.zeros(30))==['one']


def test_past_only_and_reset():
    boxes=[[1,2,21,52],[41,2,61,52]]
    samples=[(i/15,int(i>=8),boxes) for i in range(19)]
    frames=list(dense(samples))
    assert [next(iter(f['pairs'].values()))[1] for f in frames]==[0,1,0,1]
    assert np.allclose(next(iter(list(dense(samples[:7]))[-1]['pairs'].values()))[0],
                       next(iter(frames[1]['pairs'].values()))[0])


def test_persistence_and_first_warning():
    class Always:
        def vote(self,x):
            return ['a','b','c']
    boxes=[[1,2,21,52],[41,2,61,52]]
    trace=m.forecast(m.tracked([(j*.4,0,boxes) for j in range(6)]),Always())
    assert not trace[0]['alarm'] and trace[1]['alarm']
    assert m.summarize(trace,4)['status']=='premature'
    assert m.summarize(trace,3.8)['status']=='timely'
    assert m.summarize(trace,1.8)['status']=='timely'
    assert m.summarize(trace,None)['status']=='control'


def test_no_alarm_across_gap():
    class Always:
        def vote(self,x):
            return ['a','b','c']
    boxes=[[1,2,21,52],[41,2,61,52]]
    frames=m.tracked([(t,0,boxes) for t in [0,.4,2,2.4]])
    assert not any(x['alarm'] for x in m.forecast(frames,Always()))


def test_rotation():
    assert clockwise([5,6,10,15],20)==[5,5,14,10]


def test_unrelated_pair_does_not_count_as_linked():
    trace=[dict(t=1,alarm=True,votes=['a','b','c'],boxes=[[1,1,5,5],[6,1,10,5]])]
    gt={25:{'a':[1,1,5,5],'b':[17,1,20,5]}}
    result=m.assess(trace,3,gt,['a','b'],25)
    assert result['status']=='timely' and not result['first_linked']
    assert result['target_ticks']==0
