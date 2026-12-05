import sys
sys.path.insert(0, "collector")
from features import window_features


def test_rate_and_size():
    f = window_features([(0, 100), (1, 100), (2, 100), (3, 100), (4, 100)], window=5)
    assert f["msg_rate"] == 1.0 and f["mean_size"] == 100 and f["gap_std"] == 0


def test_empty_window():
    assert window_features([])["msg_rate"] == 0
