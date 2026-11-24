from chronos.benchmark import score


def test_timeqa_scoring_uses_best_reference_and_empty_answer():
    assert score("The Chief-of-Staff", ("Chief of Staff", "Chief-of-Staff")) == (1, 1)
    assert score(None, ()) == (1, 1)
    assert score(None, ("Chief of Staff",)) == (0, 0)
    assert score("Chief of Army", ("Chief of Staff",)) == (0, 2 / 3)
    assert score("a", ()) == (0, 0)
