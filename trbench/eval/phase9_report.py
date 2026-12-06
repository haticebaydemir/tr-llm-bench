"""Faz 9 raporlari.

  python -m trbench.eval.phase9_report realtext   # gercek paralel metinle baglam: TTFT ve prompt token, TR / EN
  python -m trbench.eval.phase9_report openloop   # acik dongu: varis hizina gore TTFT, gecikme, kuyruk
  python -m trbench.eval.phase9_report closed --file results/kaggle_t4x2_vllm.jsonl
                                                  # kapali dongu, kisa prompt: model x esanlilik, TR / EN (ikinci donanim)
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

REALTEXT = Path("results/gpu_9_realtext.jsonl")
OPENLOOP = Path("results/gpu_9_openloop.jsonl")


def rows(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(path)
    out = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [r for r in out if r.get("status") == "ok"]


def _med(xs: list[float]) -> float:
    return st.median(xs) if xs else float("nan")


def realtext(rs: list[dict]) -> list[dict]:
    """Model x EN uzunlugu: tekrarlarin medyani; TR / EN oranlari. Acik dongu satirlari (rate) haric."""
    rs = [r for r in rs if not r.get("rate")]
    out = []
    for m, d in sorted({(r["model"], r["doc_tokens"]) for r in rs}):
        g = {lang: [r for r in rs if (r["model"], r["doc_tokens"], r["lang"]) == (m, d, lang)] for lang in ("tr", "en")}
        if not g["tr"] or not g["en"]:
            continue
        ttft = {k: _med([r["ttft_p50_ms"] for r in v]) for k, v in g.items()}
        ptok = {k: _med([r["prompt_tokens_mean"] for r in v if r.get("prompt_tokens_mean")]) for k, v in g.items()}
        out.append({"model": m, "doc_tokens": d, "tokens_en": ptok["en"], "tokens_tr": ptok["tr"],
                    "token_ratio": ptok["tr"] / ptok["en"], "ttft_en_ms": ttft["en"], "ttft_tr_ms": ttft["tr"],
                    "ttft_ratio": ttft["tr"] / ttft["en"], "errors": sum(r["errors"] for v in g.values() for r in v),
                    "repeats": min(len(g["tr"]), len(g["en"]))})
    return out


def _prompt(r: dict) -> str:
    return f"doc {r['doc_tokens']}" if r.get("doc_tokens") else "short"


def openloop(rs: list[dict]) -> list[dict]:
    """Model x prompt turu (kisa eval / FLORES+ dokuman) x varis hizi."""
    out = []
    for m, p, rate in sorted({(r["model"], _prompt(r), r["rate"]) for r in rs}):
        g = {lang: [r for r in rs if (r["model"], _prompt(r), r["rate"], r["lang"]) == (m, p, rate, lang)]
             for lang in ("tr", "en")}
        if not g["tr"] or not g["en"]:
            continue
        row = {"model": m, "prompt": p, "rate": rate, "repeats": min(len(g["tr"]), len(g["en"])),
               # tekrar bazinda TR p95 > EN p95 kac kez (ayni tohum = ayni varis takvimi, eslesmis)
               "tr_p95_higher": sum(t["ttft_p95_ms"] > e["ttft_p95_ms"]
                                    for t, e in zip(sorted(g["tr"], key=lambda x: x.get("repeat", 0)),
                                                    sorted(g["en"], key=lambda x: x.get("repeat", 0))))}
        for lang, v in g.items():
            row[f"ttft_p50_{lang}"] = _med([r["ttft_p50_ms"] for r in v])
            row[f"ttft_p95_{lang}"] = _med([r["ttft_p95_ms"] for r in v])
            row[f"lat_p50_{lang}"] = _med([r["latency_p50_s"] for r in v])
            row[f"queue_max_{lang}"] = max((r.get("queue_waiting_max") or 0) for r in v)
            row[f"errors_{lang}"] = sum(r["errors"] for r in v)
        row["ttft_ratio"] = row["ttft_p50_tr"] / row["ttft_p50_en"]
        out.append(row)
    return out


def realtext_md(t: list[dict]) -> str:
    lines = ["| Model | EN content | Prompt tokens EN / TR | Ratio | TTFT EN / TR (ms) | TTFT ratio | Errors |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['model']} | {r['doc_tokens']:,} | {r['tokens_en']:,.0f} / {r['tokens_tr']:,.0f} | "
              f"{r['token_ratio']:.2f} | {r['ttft_en_ms']:,.0f} / {r['ttft_tr_ms']:,.0f} | {r['ttft_ratio']:.2f} | "
              f"{r['errors']} |" for r in t]
    return "\n".join(lines)


def openloop_md(t: list[dict]) -> str:
    lines = [("| Model | Prompt | Arrivals (req/s) | TTFT p50 EN / TR (ms) | TTFT p95 EN / TR (ms) | TR / EN p50 | "
              "TR p95 > EN p95 | Latency p50 EN / TR (s) | Max waiting EN / TR | Errors EN / TR |"),
             "|---|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['model']} | {r['prompt']} | {r['rate']:.2f} | {r['ttft_p50_en']:,.0f} / {r['ttft_p50_tr']:,.0f} | "
              f"{r['ttft_p95_en']:,.0f} / {r['ttft_p95_tr']:,.0f} | {r['ttft_ratio']:.2f} | "
              f"{r['tr_p95_higher']} / {r['repeats']} | "
              f"{r['lat_p50_en']:.1f} / {r['lat_p50_tr']:.1f} | {r['queue_max_en']:.0f} / {r['queue_max_tr']:.0f} | "
              f"{r['errors_en']} / {r['errors_tr']} |" for r in t]
    return "\n".join(lines)


def closed(rs: list[dict]) -> list[dict]:
    """Kapali dongu, kisa promptlar (belge ve acik dongu satirlari haric): model x quant x esanlilik, tekrar medyani."""
    rs = [r for r in rs if not r.get("rate") and not r.get("doc_tokens")]
    out = []
    for m, q, c in sorted({(r["model"], r["quant"], r["concurrency"]) for r in rs}):
        g = {lang: [r for r in rs if (r["model"], r["quant"], r["concurrency"], r["lang"]) == (m, q, c, lang)]
             for lang in ("tr", "en")}
        if not g["tr"] or not g["en"]:
            continue
        ttft = {k: _med([r["ttft_p50_ms"] for r in v]) for k, v in g.items()}
        tps = {k: _med([r["tokens_per_s"] for r in v]) for k, v in g.items()}
        out.append({"model": m, "quant": q, "concurrency": c, "ttft_en_ms": ttft["en"], "ttft_tr_ms": ttft["tr"],
                    "ttft_ratio": ttft["tr"] / ttft["en"], "tps_en": tps["en"], "tps_tr": tps["tr"],
                    "preemptions": max((r.get("preemptions") or 0) for r in g["tr"] + g["en"]),
                    "errors": sum(r.get("errors", 0) for r in g["tr"] + g["en"]),
                    "repeats": min(len(g["tr"]), len(g["en"]))})
    return out


def closed_md(t: list[dict]) -> str:
    head = ("| Model | Quant | Concurrency | TTFT p50 EN / TR (ms) | TTFT ratio | tok/s EN / TR | "
            "Preemptions (max) | Errors |")
    lines = [head, "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['model']} | {r['quant']} | {r['concurrency']} | {r['ttft_en_ms']:,.0f} / {r['ttft_tr_ms']:,.0f} | "
              f"{r['ttft_ratio']:.2f} | {r['tps_en']:.0f} / {r['tps_tr']:.0f} | {r['preemptions']:.0f} | "
              f"{r['errors']} |" for r in t]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["realtext", "openloop", "closed"])
    ap.add_argument("--file", type=Path)
    a = ap.parse_args()
    if a.kind == "realtext":
        print(realtext_md(realtext(rows(a.file or REALTEXT))))
    elif a.kind == "openloop":
        print(openloop_md(openloop(rows(a.file or OPENLOOP))))
    else:
        if a.file is None:
            ap.error("closed icin --file gerekli")
        print(closed_md(closed(rows(a.file))))


if __name__ == "__main__":
    main()
