from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from trbench.config import GPU2_PLAN_CAP_GB, SERVICE_RESERVE_GB, Phase3, load

CONFIGS = ["configs/phase3.yaml", "configs/gpu_vllm.yaml", "configs/gpu_llamacpp.yaml", "configs/gpu_probe_vllm.yaml",
           "configs/gpu_probe.yaml"]


def base(path="configs/gpu_vllm.yaml", **over):
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    d.update(over)
    return d


@pytest.mark.parametrize("path", CONFIGS)
def test_repo_configs_fit_gpu2_budget(path):
    cfg = load(path)
    for m in cfg.models:
        assert cfg.need_gb(m) + SERVICE_RESERVE_GB <= GPU2_PLAN_CAP_GB   # guard 17, alarm 20


@pytest.mark.parametrize("over,msg", [
    ({"port": 8001}, "18000-18099"),                     # baska bir servisin portu
    ({"gpu_memory_utilization": 0.80}, "servis alarmi"),  # 16 Kasim ayari
    ({"gpu_memory_utilization": 0.20, "enforce_eager": False}, "servis alarmi"),  # CUDA graph +4 GB
    ({"max_num_seqs": 2}, "max_num_seqs"),
])
def test_shared_server_rules_enforced(over, msg):
    with pytest.raises(ValidationError, match=msg):
        Phase3.model_validate(base(**over))


def test_too_big_model_rejected():
    big = {"name": "llama-3.1-8b", "quant": "fp16", "params_b": 8.0, "repo": "x"}  # 16 GB
    with pytest.raises(ValidationError, match="sigmaz"):
        Phase3.model_validate(base(models=[big]))


def test_llamacpp_kv_counts_toward_budget():
    gemma = {"name": "gemma-2-9b", "quant": "q4_k_m", "params_b": 9.2, "repo": "x",
             "weights_gb_actual": 5.8, "kv_kb_per_token": 344}           # 8 slot: KV ~4 GB
    with pytest.raises(ValidationError, match="sigmaz"):
        Phase3.model_validate(base("configs/gpu_llamacpp.yaml", models=[gemma]))
    ok = load("configs/gpu_llamacpp.yaml")
    g = next(m for m in ok.models if m.name == "gemma-2-9b")
    assert ok.conc(g) == [1, 2]


def test_runs_scale_requests_and_carry_engine():
    runs = load("configs/gpu_llamacpp.yaml").runs()
    assert {r["engine"] for r in runs} == {"llamacpp"}
    assert {r["n_requests"] for r in runs if r["concurrency"] == 8} == {32}
    assert {r["n_requests"] for r in runs if r["concurrency"] == 1} == {16}


def _cfg(**kw):
    from trbench.config import Phase3
    base = {"engine": "llamacpp", "port": 18010, "max_model_len": 1024, "max_tokens": 16, "max_num_seqs": 1,
                "concurrency": [1], "langs": ["tr", "en"], "repeats": 2,
                "models": [{"name": "m", "quant": "q4_k_m", "params_b": 7.0, "repo": "/x", "weights_gb_actual": 4.4}]}
    return Phase3(**{**base, **kw})


def test_runs_doc_tokens_interleave_languages():
    runs = _cfg(doc_tokens=[1024, 4096]).runs()
    assert [(r["doc_tokens"], r["repeat"], r["lang"]) for r in runs[:4]] == [
        (1024, 0, "tr"), (1024, 0, "en"), (1024, 1, "tr"), (1024, 1, "en")]
    assert all(r["concurrency"] == 1 for r in runs)


def test_runs_arrival_rates_and_exclusive():
    import pytest
    runs = _cfg(max_num_seqs=8, arrival_rates=[0.2, 0.4], open_loop_requests=16).runs()
    assert len(runs) == 2 * 2 * 2 and runs[0]["rate"] == 0.2 and runs[0]["n_requests"] == 16
    with pytest.raises(ValueError):
        _cfg(arrival_rates=[0.2], doc_tokens=[1024, 4096])
    both = _cfg(max_num_seqs=8, arrival_rates=[0.2], doc_tokens=[1024]).runs()
    assert all(r["rate"] == 0.2 and r["doc_tokens"] == 1024 for r in both)
    assert _cfg(doc_tokens=[1024]).fingerprint(_cfg().models[0]) != _cfg().fingerprint(_cfg().models[0])


def test_exclusive_host_skips_shared_gpu_budget(monkeypatch):
    import pytest

    import trbench.host
    from trbench.config import load
    with pytest.raises(ValueError):                       # sunucu: 8 GB paya sigmaz
        load("configs/kaggle/k4_vllm_tp2.yaml")
    monkeypatch.setattr(trbench.host, "EXCLUSIVE", True)  # Kaggle: GPU yalnizca bize ait
    assert len(load("configs/kaggle/k4_vllm_tp2.yaml").runs()) == 72
