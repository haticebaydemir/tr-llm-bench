from trbench.eval.phase9_report import (
    closed,
    closed_md,
    openloop,
    openloop_md,
    realtext,
    realtext_md,
)


def _rt(model, d, lang, ttft, ptok):
    return {"status": "ok", "model": model, "doc_tokens": d, "lang": lang, "ttft_p50_ms": ttft,
            "prompt_tokens_mean": ptok, "errors": 0}


def test_realtext_ratios_use_medians():
    rs = [_rt("m", 1024, "en", t, 1030) for t in (100, 110, 900)] + \
         [_rt("m", 1024, "tr", t, 2270) for t in (200, 220, 230)]
    (r,) = realtext(rs)
    assert r["ttft_en_ms"] == 110 and r["ttft_tr_ms"] == 220 and r["ttft_ratio"] == 2.0
    assert round(r["token_ratio"], 2) == 2.20 and r["repeats"] == 3
    assert "| m | 1,024 |" in realtext_md([r])


def test_openloop_needs_both_languages():
    base = {"status": "ok", "model": "m", "rate": 0.4, "ttft_p50_ms": 500.0, "ttft_p95_ms": 900.0,
            "latency_p50_s": 9.0, "queue_waiting_max": 2, "errors": 0}
    assert openloop([{**base, "lang": "tr"}]) == []
    (r,) = openloop([{**base, "lang": "tr", "ttft_p50_ms": 800.0}, {**base, "lang": "en"}])
    assert r["ttft_ratio"] == 1.6 and r["queue_max_tr"] == 2
    assert "0.4" in openloop_md([r])


def test_openloop_separates_doc_runs_from_short_prompts():
    base = {"status": "ok", "model": "m", "rate": 0.4, "ttft_p50_ms": 500.0, "ttft_p95_ms": 900.0,
            "latency_p50_s": 9.0, "queue_waiting_max": 2, "errors": 0}
    rs = [{**base, "lang": "tr"}, {**base, "lang": "en"},
          {**base, "lang": "tr", "doc_tokens": 1024, "ttft_p50_ms": 2000.0}, {**base, "lang": "en", "doc_tokens": 1024}]
    t = openloop(rs)
    assert len(t) == 2 and {r["prompt"] for r in t} == {"short", "doc 1024"}


def test_closed_skips_doc_and_rate_rows_and_takes_medians():
    base = {"status": "ok", "model": "m", "quant": "fp16", "concurrency": 8, "errors": 0, "preemptions": 0.0}
    rs = [{**base, "lang": "en", "ttft_p50_ms": t, "tokens_per_s": 200.0} for t in (100, 110, 500)] + \
         [{**base, "lang": "tr", "ttft_p50_ms": t, "tokens_per_s": 190.0} for t in (150, 165, 170)] + \
         [{**base, "lang": "tr", "ttft_p50_ms": 9999, "tokens_per_s": 1.0, "doc_tokens": 1024},
          {**base, "lang": "en", "ttft_p50_ms": 9999, "tokens_per_s": 1.0, "rate": 0.4}]
    (r,) = closed(rs)
    assert r["ttft_en_ms"] == 110 and r["ttft_tr_ms"] == 165 and r["ttft_ratio"] == 1.5 and r["repeats"] == 3
    assert "| m | fp16 | 8 | 110 / 165 | 1.50 | 200 / 190 | 0 | 0 |" in closed_md([r])
