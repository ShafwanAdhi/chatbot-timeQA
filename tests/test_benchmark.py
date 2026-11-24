from chronos.benchmark import quota_wait_seconds, score


def test_timeqa_scoring_uses_best_reference_and_empty_answer():
    assert score("The Chief-of-Staff", ("Chief of Staff", "Chief-of-Staff")) == (1, 1)
    assert score(None, ()) == (1, 1)
    assert score(None, ("Chief of Staff",)) == (0, 0)
    assert score("Chief of Army", ("Chief of Staff",)) == (0, 2 / 3)
    assert score("a", ()) == (0, 0)


def test_quota_wait_preserves_provider_retry_after():
    assert quota_wait_seconds("556") == 556
    assert quota_wait_seconds("8") == 8
    assert quota_wait_seconds("unknown") == 35
