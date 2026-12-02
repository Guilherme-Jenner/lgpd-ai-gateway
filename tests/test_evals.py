from evals.run_evals import run_all_evals


def test_eval_suite_meets_lgpd_cache_and_fallback_targets():
    summary = run_all_evals()

    assert summary.recall == 1.0
    assert summary.false_positives == 0
    assert summary.roundtrip_failures == 0
    assert summary.p95_latency_ms < 15.0
    assert summary.cache_accuracy == 1.0
    assert summary.fallback_429_ok is True
    assert summary.fallback_503_ok is True
    # README lists these gaps: update it (and move the case to pii_cases) when one is closed.
    assert summary.open_gaps == summary.known_gaps
