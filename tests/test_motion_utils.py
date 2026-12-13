import numpy as np
import pytest

from task1_conveyor.motion_utils import MotionConfig,State,inliers,smooth


def test_hysteresis():
    state = State(MotionConfig(state_frames=2))
    assert [state.update(s) for s in (.4,.4,0,.06,0,0,.3,.3,None)] == [
        "UNKNOWN","RUNNING","RUNNING","RUNNING","RUNNING","STOPPED","STOPPED","RUNNING","UNKNOWN"]


def test_robust_filter():
    assert inliers(np.array([.5,.51,2,.49]),.05).tolist()==[True,True,False,True]
    assert smooth(.4,.6,.5)==pytest.approx(.5)


def test_config():
    with pytest.raises(ValueError):
        MotionConfig(window=2)

