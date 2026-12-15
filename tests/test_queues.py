import threading
import time

from gestocam.queues import LatestSlot


def test_keeps_only_latest() -> None:
    slot: LatestSlot[int] = LatestSlot()
    for i in range(5):
        slot.put(i)
    assert slot.dropped == 4
    assert slot.seq == 5
    assert slot.peek() == 4
    assert slot.get() == 4
    assert slot.get(timeout=0) is None


def test_get_times_out() -> None:
    slot: LatestSlot[int] = LatestSlot()
    t0 = time.perf_counter()
    assert slot.get(timeout=0.05) is None
    assert time.perf_counter() - t0 >= 0.04


def test_get_wakes_on_put() -> None:
    slot: LatestSlot[str] = LatestSlot()
    threading.Timer(0.02, slot.put, args=("x",)).start()
    assert slot.get(timeout=2) == "x"
