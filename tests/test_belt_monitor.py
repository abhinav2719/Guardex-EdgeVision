from types import SimpleNamespace

import numpy as np
import pytest

from task1_conveyor.belt_monitor import BeltMonitor


def monitor():
    return BeltMonitor(SimpleNamespace(scale=100.,roi_mask=np.full((120,400),255,np.uint8)))


def texture():
    return np.random.default_rng(7).integers(40,65,(120,400,3),dtype=np.uint8)


@pytest.mark.parametrize("shift",[0,2,-2])
def test_empty_belt_translation(shift):
    m = monitor()
    frame = texture()
    for i in range(6):
        r = m.update(np.roll(frame,i*shift,axis=1),i/25)
    assert r["belt_valid"]
    assert r["belt_mps"]==pytest.approx(shift*.25,abs=.02)
    assert r["state"]==("RUNNING" if shift else "STOPPED")


def test_mask():
    m = monitor()
    mask = m.mask([(1,.4,.5,.3)])
    assert not mask[50,120] and not mask[50,95] and not mask[0,200]
    assert mask[60,210]
    assert not m.mask([],np.full_like(mask,255)).any()


def test_no_texture_unknown_and_recovery():
    m = monitor()
    frame = np.full((120,400,3),50,np.uint8)
    for i in range(6):
        result = m.update(frame,i/30)
        assert result["belt_mps"] is None and result["state"]=="UNKNOWN"
    for i in range(6,12):
        result = m.update(np.roll(texture(),i*2,axis=1),i/30)
    assert result["state"]=="RUNNING"
    assert not m.update(frame,11/30)["belt_valid"]

