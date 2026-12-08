"""Largest-remainder quotas for cross-subject allocation (ADR-043)."""

from itemtriage import allocate


def test_quotas_sum_to_k_and_follow_rate_times_size():
    q = allocate.quotas({"a": 0.2, "b": 0.1, "c": 0.0}, {"a": 50, "b": 100, "c": 30}, 18)
    assert q == {"a": 9, "b": 9, "c": 0}
    q = allocate.quotas({"a": 1.0, "b": 1.0, "c": 1.0}, {"a": 1, "b": 1, "c": 1}, 2)
    assert q == {"a": 1, "b": 1, "c": 0}  # remainder ties go to the first name


def test_quotas_cap_at_subject_size_and_reshare():
    q = allocate.quotas({"a": 0.9, "b": 0.01}, {"a": 5, "b": 100}, 20)
    assert q == {"a": 5, "b": 15}


def test_share_above_p90_is_label_free_and_per_subject():
    import numpy as np

    subj = np.array(["x"] * 5 + ["y"] * 5)
    cw = np.arange(10, dtype=float)
    r = allocate.estimate("share_above_p90", subj, cw, np.zeros(10))
    assert r == {"x": 0.0, "y": 0.2}
