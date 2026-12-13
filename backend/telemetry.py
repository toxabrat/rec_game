"""Request-local timing and a side-effect-free readiness check."""
from contextvars import ContextVar
from time import perf_counter

rank_times = ContextVar("rank_times", default=None)


def timed_rank(fn, *args, **kwargs):
    times = rank_times.get()
    if times is None:
        return fn(*args, **kwargs)
    start = perf_counter()
    result = fn(*args, **kwargs)
    times.append(perf_counter() - start)
    return result


def model_ready(engine, adaptive):
    """Run the active ranker without touching profiles or user traffic metrics."""
    history = {key: ("like" if i % 2 else "skip") for i, key in enumerate(engine.ids[:6])}
    pool = set(engine.ids) - history.keys()
    try:
        if adaptive is None:
            feed = engine.rank([], history, (), pool)
        else:
            feed, _ = adaptive.rank([], history, pool, answered=len(history), recent=list(history)[:2])
        return bool(feed and feed[0] in pool)
    except Exception:
        return False
