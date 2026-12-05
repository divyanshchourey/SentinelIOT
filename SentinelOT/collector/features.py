import statistics

WINDOW = 5
COLS = ["msg_rate", "bytes_rate", "mean_size", "gap_mean", "gap_std"]


def window_features(items, window=WINDOW):
    """items: list of (timestamp, payload_size) seen in one window."""
    n = len(items)
    sizes = [s for _, s in items]
    ts = [t for t, _ in items]
    gaps = [b - a for a, b in zip(ts, ts[1:])] or [window]
    return {
        "msg_rate": n / window,
        "bytes_rate": sum(sizes) / window,
        "mean_size": sum(sizes) / n if n else 0.0,
        "gap_mean": statistics.mean(gaps),
        "gap_std": statistics.pstdev(gaps),
    }
