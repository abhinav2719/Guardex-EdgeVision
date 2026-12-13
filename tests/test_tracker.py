from task1_conveyor.config import Config
from task1_conveyor.detector import Detection
from task1_conveyor.tracker import Tracker


def det(x):
    return Detection((x-.2,.2,.4,.4),(x,.4),1.)


def test_recover_and_expire():
    tracker = Tracker(Config(min_hits=2,max_missed=2))
    a,b = tracker.update([det(.5),det(1.3)])
    assert a.state == "tentative"
    tracker.update([det(1.34),det(.54)])
    assert a.position[0] < b.position[0] and a.state == "confirmed"
    tracker.update([])
    assert a.state == "lost"
    assert tracker.update([det(.62)])[0] is a
    for _ in range(3):
        tracker.update([])
    assert not tracker.tracks
    assert tracker.update([det(.62)])[0].id > b.id


def test_stationary_and_gating():
    tracker = Tracker(Config(trail=4))
    for _ in range(20):
        tracks = tracker.update([det(1)])
        assert len(tracks)==1 and tracks[0].id==1
    assert len(tracks[0].history)==4
    assert tracker.update([det(2)])[1].id == 2

