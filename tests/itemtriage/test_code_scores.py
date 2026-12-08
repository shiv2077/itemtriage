"""Study 3 scorer math on small hand-checked matrices."""

import numpy as np

from itemtriage import code_scores


def test_consensus_scores_the_unit_that_good_samples_fail():
    # 4 samples x 3 units. Samples 0-2 pass units 0 and 1 and fail unit 2: the classic wrong-test pattern.
    M = np.array([[1, 1, 0], [1, 1, 0], [1, 1, 0], [0, 0, 0]], bool)
    s, single = code_scores.consensus(M)
    assert not single and s == 1.0


def test_consensus_counts_failures_among_samples_that_pass_the_rest():
    M = np.array([[1, 1, 1], [1, 1, 1], [0, 1, 1]], bool)
    assert code_scores.consensus(M) == (1 / 3, False)   # all three pass units 1-2; one fails unit 0
    M = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]], bool)
    assert code_scores.consensus(M) == (0.0, False)


def test_consensus_needs_two_qualifying_samples_and_falls_back_for_one_unit():
    M = np.array([[1, 1, 0], [0, 0, 0]], bool)
    assert code_scores.consensus(M)[0] == 0.0
    assert code_scores.consensus(np.array([[1], [0], [0], [1]], bool)) == (0.5, True)


def test_output_agree():
    outs = [["3", "a"], ["3", "b"], ["3", "b"], None, ["4", None]]
    assert code_scores.output_agree(outs, ["3", "a"]) == 2 / 3        # unit 1: mode "b" (2 of 3) differs from "a"
    assert code_scores.output_agree(outs, ["3", "b"]) == 0.0
    assert code_scores.output_agree(outs, None) == 0.0
