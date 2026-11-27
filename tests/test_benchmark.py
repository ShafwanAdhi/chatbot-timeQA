from chronos.benchmark import paired_scores, quota_wait_seconds, ranked_passage_hash, score


def test_legacy_label_requires_one_supported_answer_in_a_shared_quote():
    from chronos.benchmark import select_legacy_label

    base = "Foreign Trade Minister"
    label = "Minister of Trade and Industry (Foreign Trade Minister)"
    result = dict(status="SUPPORTED", answers=[label], conflicts=[],
                  evidence=[dict(answer=label, quote=f"Alice served as {label} from 1987 to 1991.")])
    assert select_legacy_label(base, result) == label
    assert select_legacy_label(None, result) is None
    assert select_legacy_label(base, result | {"status": "TENTATIVE"}) == base
    assert select_legacy_label(base, result | {"conflicts": [label]}) == base
    assert select_legacy_label(base, result | {"answers": [label, "Mayor"]}) == base
    assert select_legacy_label("Minister of Trade and Industry Affairs", result) == "Minister of Trade and Industry Affairs"
    assert select_legacy_label(base, result | {"evidence": [{"answer": label, "quote": base}]}) == base


def test_timeqa_scoring_uses_best_reference_and_empty_answer():
    assert score("The Chief-of-Staff", ("Chief of Staff", "Chief-of-Staff")) == (1, 1)
    assert score(None, ()) == (1, 1)
    assert score(None, ("Chief of Staff",)) == (0, 0)
    assert score("Chief of Army", ("Chief of Staff",)) == (0, 2 / 3)
    assert score("a", ()) == (1, 1)
    assert score(None, ("",)) == (1, 1)
    assert score("!", ("Team",)) == (0, 0)


def test_quota_wait_preserves_provider_retry_after():
    assert quota_wait_seconds("556") == 556
    assert quota_wait_seconds("8") == 8
    assert quota_wait_seconds("unknown") == 35


def test_passage_fingerprint_detects_order_changes():
    assert ranked_passage_hash(["a", "b"]) != ranked_passage_hash(["b", "a"])
    assert ranked_passage_hash(["ab", "c"]) != ranked_passage_hash(["a", "bc"])


def test_paired_scores_exclude_provider_failure_from_both_methods():
    def row(idx, em, error=None):
        return dict(id=["dev", "easy", idx], passage_hash="same", em=em, f1=float(em), error=error)

    report = paired_scores([row("1", 1), row("2", 1)], [row("1", 0), row("2", 0, "TIMEOUT")])
    assert report["all"] == {
        "paired": 1, "excluded_provider_errors": 1, "reference_em": 1.0, "candidate_em": 0.0,
        "reference_f1": 1.0, "candidate_f1": 0.0,
    }


def test_page_bootstrap_keeps_questions_from_same_page_together():
    from chronos.benchmark import page_bootstrap

    pairs = [
        (["dev", "easy", "/wiki/A#0"], 0, 1),
        (["dev", "hard", "/wiki/A#1"], 1, 0),
        (["dev", "hard", "/wiki/B#0"], 0, 0),
    ]
    assert page_bootstrap(pairs) == [0.0, 0.0]


def test_paired_scores_count_model_output_failure_as_a_miss():
    row = dict(id=["dev", "easy", "/wiki/A#0"], passage_hash="same", em=1, f1=1.0, error=None)
    invalid = row | dict(em=0, f1=0.0, error="GROQ_INVALID_OUTPUT")
    report = paired_scores([row], [invalid], include_ci=True)
    assert report["all"]["paired"] == 1
    assert report["all"]["delta_em_ci95"] == [-1.0, -1.0]
