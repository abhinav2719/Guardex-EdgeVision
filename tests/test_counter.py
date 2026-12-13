from types import SimpleNamespace

from task1_conveyor.config import Config
from task1_conveyor.counter import Counter


def track(x,uid=1,state="confirmed"):
    return SimpleNamespace(position=(x,.4),id=uid,state=state)


def test_once_after_jitter_and_loss():
    counter = Counter(2,Config())
    for i,x in enumerate([1.8,2.01,1.99,2.,2.01]):
        assert not counter.update([track(x)],i,i/30)
    assert not counter.update([track(2.2,state="lost")],5,.2)
    assert counter.update([track(2.1)],6,.2)==[dict(track_id=1,frame_index=6,timestamp_s=.2)]
    for x in (1.8,2.1):
        assert not counter.update([track(x)],7,.3)
    assert counter.total==1


def test_multiple_and_reverse():
    counter = Counter(2,Config(direction=-1))
    assert not counter.update([track(2.3),track(2.2,2),track(1.7,3)],0,0)
    events = counter.update([track(1.9),track(1.7,2),track(2.3,3)],1,.1)
    assert [e["track_id"] for e in events]==[1,2]


def test_tentative():
    counter = Counter(2,Config())
    for x in (1.8,2.1):
        assert not counter.update([track(x,state="tentative")],0,0)
    assert not counter.update([],1,.1)

