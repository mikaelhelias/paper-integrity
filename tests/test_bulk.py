# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the sharded multi-core bulk PRNG scanner (`integrity scan-bulk`) and lazy PDF fast-path."""
from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from integrity.bulk import (
    BulkConfig,
    collect_items,
    in_shard,
    load_manifest,
    parse_shard,
    run_bulk_scan,
    s3_to_https,
)
from integrity.cli import main
from integrity.detectors import prng
from integrity.store import Store


def _make_vector_pdf(path: Path, vals: np.ndarray, caption: str) -> Path:
    pdf = pymupdf.open()
    page = pdf.new_page(width=600, height=800)
    pts = [pymupdf.Point(70.0 + i * 16.0, 320.0 - float(v) * 28.0) for i, v in enumerate(vals)]
    sh = page.new_shape()
    sh.draw_polyline(pts)
    sh.finish(color=(0.1, 0.2, 0.7), width=1.2)
    sh.commit()
    page.insert_textbox(pymupdf.Rect(70, 340, 520, 380), caption, fontsize=10)
    pdf.save(path)
    pdf.close()
    return path


def test_lazy_pdf_fast_path_skips_clean_and_flags_prng(tmp_path):
    clean = _make_vector_pdf(
        tmp_path / "clean.pdf",
        np.random.RandomState(987654321).randn(24),
        "Figure 1. Empirical measurements.",
    )
    flagged = _make_vector_pdf(
        tmp_path / "flagged.pdf",
        np.random.RandomState(42).randn(24) * 3.0 + 12.0,
        "Figure 3. Measured clinical cohort response.",
    )

    doc_c, hits_c = prng.scan_pdf_prng_fast(clean)
    assert doc_c is None and hits_c == []

    doc_f, hits_f = prng.scan_pdf_prng_fast(flagged)
    assert doc_f is not None and len(hits_f) == 1
    assert hits_f[0].details["generator"] == "numpy_mt19937_randn"
    assert hits_f[0].details["seed"] == 42
    assert hits_f[0].location.figure == "Figure 3"


def test_scan_bulk_cli_folder_resume_and_import_db(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _make_vector_pdf(corpus / "clean.pdf", np.random.RandomState(987654321).randn(20), "Measured control.")
    _make_vector_pdf(corpus / "hit.pdf", np.random.RandomState(42).randn(20), "Measured treated cohort.")
    _make_vector_pdf(
        corpus / "simulated.pdf",
        np.random.RandomState(42).randn(20),
        "Figure 1. Simulated synthetic data generated with np.random.seed(42).",
    )
    csv_vals = np.random.default_rng(7).standard_normal(18) * 5.0 + 20.0
    (corpus / "source.csv").write_text(
        "id,val\n" + "\n".join(f"S{i},{v:.6f}" for i, v in enumerate(csv_vals)) + "\n",
        encoding="utf-8",
    )

    out = tmp_path / "hits.jsonl"
    db = tmp_path / "hits.sqlite"
    assert main(["scan-bulk", str(corpus), "--out", str(out), "--import-db", str(db), "--workers", "2", "--resume"]) == 0

    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Only hit.pdf and source.csv should be emitted (clean.pdf has no hit; simulated.pdf is INFO < default weak)
    assert len(lines) == 2
    hit_names = {Path(r["file"]["path"]).name for r in lines}
    assert hit_names == {"hit.pdf", "source.csv"}

    with Store(db) as store:
        papers = store.papers()
        assert len(papers) == 2

    # Second run with --resume skips all 4 completed items
    summary = run_bulk_scan(collect_items([str(corpus)]), out, workers=1, resume=True)
    assert summary.skipped_resume == 4
    assert summary.scanned == 0


def test_scan_bulk_streams_corpus_tarball_in_memory(tmp_path):
    staging = tmp_path / "stage"
    staging.mkdir()
    p_clean = _make_vector_pdf(staging / "a_clean.pdf", np.random.RandomState(111222333).randn(20), "Empirical.")
    p_hit = _make_vector_pdf(staging / "b_hit.pdf", np.random.RandomState(123).randn(20), "Patient cohort.")
    p_csv = staging / "c_data.csv"
    vals = np.random.RandomState(42).rand(18) * 100.0
    p_csv.write_text("k,v\n" + "\n".join(f"{i},{v:.6f}" for i, v in enumerate(vals)) + "\n", encoding="utf-8")

    tar_path = tmp_path / "pmc_chunk_001.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        for f in (p_clean, p_hit, p_csv):
            tar.add(f, arcname=f"PMC999999/{f.name}")

    out = tmp_path / "tar_hits.jsonl"
    summary = run_bulk_scan([str(tar_path)], out, workers=1, config=BulkConfig())
    assert summary.scanned == 3
    assert summary.hits == 2
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert all("::PMC999999/" in r["file"]["path"] for r in lines)


def test_manifest_parsing_sharding_and_s3_uri(tmp_path):
    assert s3_to_https("s3://pmc-oa-opendata/oa_comm/xml/all/PMC123.xml") == (
        "https://pmc-oa-opendata.s3.amazonaws.com/oa_comm/xml/all/PMC123.xml"
    )
    assert parse_shard("2/16") == (2, 16)
    with pytest.raises(ValueError):
        parse_shard("0/16")
    with pytest.raises(ValueError):
        parse_shard("17/16")

    # Deterministic disjoint sharding covers 100% of items
    keys = [f"PMC{100000 + i}" for i in range(50)]
    shards = [{k for k in keys if in_shard(k, (s, 4))} for s in range(1, 5)]
    assert sum(len(s) for s in shards) == 50
    assert set().union(*shards) == set(keys)

    # Manifest formats: txt, csv, jsonl
    m_txt = tmp_path / "m.txt"
    m_txt.write_text("# comment\nPMC12345\ns3://pmc-oa-opendata/a.pdf\n", encoding="utf-8")
    assert load_manifest(m_txt) == ["PMC12345", "s3://pmc-oa-opendata/a.pdf"]

    m_csv = tmp_path / "m.csv"
    m_csv.write_text("title,pmcid\nStudy A,PMC11111\nStudy B,PMC22222\n", encoding="utf-8")
    assert load_manifest(m_csv) == ["PMC11111", "PMC22222"]

    m_jsonl = tmp_path / "m.jsonl"
    m_jsonl.write_text('{"pdf_url":"s3://b/1.pdf"}\n{"pmcid":"PMC33333"}\n', encoding="utf-8")
    assert load_manifest(m_jsonl) == ["s3://b/1.pdf", "PMC33333"]


def test_scan_bulk_presets_fast_and_full(tmp_path):
    from integrity.bulk import resolve_bulk_tools

    assert resolve_bulk_tools("prng") == ("prng-data",)
    fast = resolve_bulk_tools("fast")
    assert "prng-data" in fast and "tortured-phrases" in fast and "image-duplication" not in fast
    full = resolve_bulk_tools("full")
    assert "image-duplication" in full and "hidden-text" in full and "cross-paper-images" not in full
    assert resolve_bulk_tools("fast", skip=["ai-text"]) == tuple(t for t in fast if t != "ai-text")

    corpus = tmp_path / "mixed"
    corpus.mkdir()
    # Paper 1: tortured phrase + clean curve (caught by --preset fast, NOT by --preset prng)
    _make_vector_pdf(
        corpus / "tortured.pdf",
        np.random.RandomState(555666777).randn(20),
        "We trained a counterfeit consciousness classifier on clinical outcomes.",
    )
    # Paper 2: clean paper (not emitted)
    _make_vector_pdf(
        corpus / "clean.pdf",
        np.random.RandomState(777888999).randn(20),
        "Standard baseline measurements of serum albumin.",
    )

    out_fast = tmp_path / "fast_hits.jsonl"
    assert main(["scan-bulk", str(corpus), "--preset", "fast", "--out", str(out_fast), "--workers", "1"]) == 0
    lines = [json.loads(line) for line in out_fast.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert Path(lines[0]["file"]["path"]).name == "tortured.pdf"
    assert any(f["category"] == "tortured_phrases" for f in lines[0]["findings"])


def test_embeddings_cross_panel_batching_and_provider_selection(monkeypatch):
    from integrity.images import embeddings

    class _FakeOrt:
        @staticmethod
        def get_available_providers():
            return ["CPUExecutionProvider", "CUDAExecutionProvider"]

    monkeypatch.delenv("INTEGRITY_ONNX_PROVIDERS", raising=False)
    assert embeddings._select_providers(_FakeOrt) == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    monkeypatch.setenv("INTEGRITY_ONNX_PROVIDERS", "CPUExecutionProvider")
    assert embeddings._select_providers(_FakeOrt) == ["CPUExecutionProvider"]

    monkeypatch.setenv("INTEGRITY_ONNX_THREADS", "2")
    assert embeddings._onnx_threads() == 2

    pytest.importorskip("cv2")  # panels are resized with OpenCV (the "learned" extra)
    # Verify _features_batch invokes _embed_inputs ONCE across all 4 panels instead of 4 separate calls
    calls: list[int] = []

    def _fake_embed(inputs):
        calls.append(len(inputs))
        rng = np.random.RandomState(len(inputs))
        vecs = rng.randn(len(inputs), 16).astype(np.float32)
        return vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)

    monkeypatch.setattr(embeddings, "_embed_inputs", _fake_embed)
    rng = np.random.RandomState(1)
    panels = [rng.randint(0, 255, (48, 48), dtype=np.uint8) for _ in range(4)]
    cache: dict = {}
    sim = embeddings.similarity(panels, cache=cache)
    assert sim.shape == (4, 4)
    assert calls == [4 * 13]  # 1 single batched call for all 4 panels * (8 orientations + 5 tiles)
    # Second call hits cache completely (0 additional _embed_inputs calls)
    embeddings.similarity(panels, cache=cache)
    assert len(calls) == 1


def test_panelindex_incremental_cache_and_lru(tmp_path):
    import sqlite3

    from integrity.images.ops import phash, variants
    from integrity.images.panelindex import Panel, PanelIndex, _decode, _encode, resize

    db = sqlite3.connect(str(tmp_path / "idx.sqlite"))
    idx = PanelIndex(db)

    def _make_panel(seed: int) -> Panel:
        arr = np.random.RandomState(seed).randint(0, 255, (96, 96), dtype=np.uint8)
        small = resize(arr.astype(np.float32), 32, 32)
        vh = np.array([phash(v) for v in variants(small)], dtype=np.uint64)
        jpeg = _encode(arr)
        return Panel({"page": 2}, int(vh[0]), vh, jpeg, _decode(jpeg))

    p1 = _make_panel(11)
    p2 = _make_panel(11)  # identical image in another paper
    idx.replace("sha1", "work1", [p1])
    rows, hashes = idx.snapshot_arrays("work2")
    assert len(rows) == 1 and len(hashes) == 1
    # Detail should already be pre-populated in LRU cache after commit_replace
    predecoded, raw_blobs = idx.fetch_details_cached({rows[0][0]})
    assert rows[0][0] in predecoded and not raw_blobs

    matches = idx.search([p2], "work2")
    assert len(matches) == 1 and matches[0].sha256 == "sha1"
    db.close()


def test_effective_workers_honours_env_cap(monkeypatch):
    from integrity import bulk
    from integrity.bulk import effective_workers

    monkeypatch.setattr(bulk.os, "cpu_count", lambda: 24)  # the same answer on any machine
    monkeypatch.delenv("INTEGRITY_MAX_WORKERS", raising=False)
    assert effective_workers(16, 100) == 16
    monkeypatch.setenv("INTEGRITY_MAX_WORKERS", "8")
    assert effective_workers(None, 100) == 8
    assert effective_workers(24, 100) == 8
    assert effective_workers(4, 100) == 4
    assert effective_workers(8, 3) == 3


