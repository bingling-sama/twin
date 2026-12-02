"""Tests for TWIN_ENABLE_TEXT_SEARCH deployment switch and vector backfill."""

import io
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from twin.core.config import Settings
from twin.services.cluster import discover_similar_batches
from twin.services.index_service import (
    backfill_missing_embeddings,
    index_batch,
    index_single,
)
from twin.services.indexer import Indexer, indexer
from twin.services.search import search, search_by_text
from twin.services.sync import sync_images_dir


def _make_skin(color: tuple[int, int, int], size: tuple[int, int] = (64, 64)) -> Image.Image:
    """Create a deterministic RGB Minecraft skin texture matching classifier UV regions."""
    w, h = size
    img = Image.new("RGB", (w, h), (255, 255, 255))
    # Head (8..24, 8..24), torso (20..36, 20..32), right leg (4..12, 20..32) + arm (44..52, 20..32)
    for x in range(8, 24):
        for y in range(8, 24):
            img.putpixel((x, y), color)
    for x in range(20, 36):
        for y in range(20, 32):
            img.putpixel((x, y), color)
    for x in range(44, 52):
        for y in range(20, 32):
            img.putpixel((x, y), color)
    if h == 64:
        for x in range(16, 40):
            for y in range(48, 60):
                img.putpixel((x, y), color)
    return img


def _make_cape(color: tuple[int, int, int, int]) -> Image.Image:
    """Create a 64x32 cape texture (opaque cape rect at [0..22, 0..17], empty bottom-right)."""
    img = Image.new("RGBA", (64, 32), (0, 0, 0, 0))
    for x in range(1, 21):
        for y in range(1, 16):
            img.putpixel((x, y), color)
    return img


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _patch_settings(monkeypatch, s: Settings) -> None:
    for mod in (
        "twin.core.config",
        "twin.main",
        "twin.api.routes",
        "twin.services.indexer",
        "twin.services.index_service",
        "twin.services.sync",
        "twin.services.search",
        "twin.services.cluster",
    ):
        monkeypatch.setattr(f"{mod}.settings", s)


def test_default_setting_is_false():
    """TWIN_ENABLE_TEXT_SEARCH defaults to False."""
    assert Settings().enable_text_search is False


def test_disabled_startup_skips_model_and_embeddings_while_search_and_discover_work(monkeypatch):
    """When enable_text_search=False, startup skips load_model and indexing skips CLIP."""
    import twin.main as main_mod
    from twin.main import app

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        idx_dir = tmp / "index"
        img_dir = tmp / "images"
        ext_dir = tmp / "external"
        idx_dir.mkdir()
        img_dir.mkdir()
        ext_dir.mkdir()

        # Pre-populate images_dir and external batch dir with duplicate skins + cape
        _make_skin((220, 40, 40)).save(img_dir / "sync_red.png")
        _make_skin((40, 180, 90)).save(ext_dir / "dup_green_1.png")
        _make_skin((40, 180, 90)).save(ext_dir / "dup_green_2.png")
        _make_cape((30, 80, 210, 255)).save(ext_dir / "cape_blue.png")

        s = Settings(
            index_path=str(idx_dir),
            images_dir=str(img_dir),
            faiss_index_type="flat",
            enable_text_search=False,
            sync_on_startup=True,
        )
        _patch_settings(monkeypatch, s)
        indexer._indices = {ds: None for ds in indexer.KNOWN_DATASOURCES}
        indexer._binary_indices = {ds: None for ds in indexer.KNOWN_DATASOURCES}
        indexer._metadatas = {ds: [] for ds in indexer.KNOWN_DATASOURCES}

        load_calls = []
        embed_calls = []

        monkeypatch.setattr(main_mod, "load_model", lambda **kw: load_calls.append(kw))
        monkeypatch.setattr(
            "twin.services.index_service.compute_embedding",
            lambda *_a, **_kw: embed_calls.append("single"),
        )
        monkeypatch.setattr(
            "twin.services.index_service.compute_embeddings",
            lambda *_a, **_kw: embed_calls.append("batch"),
        )

        with TestClient(app) as client:
            assert load_calls == []
            assert embed_calls == []

            h = client.get("/api/v1/health")
            assert h.status_code == 200
            h_data = h.json()
            assert h_data["text_search_enabled"] is False
            assert h_data["indexed_count"] == 1
            assert h_data["pending_embeddings"] == 0

            cfg = client.get("/api/v1/config")
            assert cfg.status_code == 200
            assert cfg.json()["enable_text_search"] is False

            # Text search must return explicit 403
            ts = client.post("/api/v1/search/text", json={"query": "red skin"})
            assert ts.status_code == 403
            assert "TWIN_ENABLE_TEXT_SEARCH" in ts.json()["detail"]

            # Float-only management ops are safely guarded while disabled
            assert client.post("/api/v1/index/train").json()["status"] == "skipped"
            gpu_res = client.post("/api/v1/index/gpu", json={"enabled": True}).json()
            assert gpu_res["status"] == "skipped"
            cfg_res = client.patch("/api/v1/config", json={"faiss_index_type": "hnsw"})
            assert cfg_res.status_code == 400

            # Single upload + batch import still skip CLIP and populate pHash + metadata
            skin_bytes = _png_bytes(_make_skin((230, 210, 40)))
            up = client.post(
                "/api/v1/index",
                files={"file": ("single_yellow.png", skin_bytes, "image/png")},
            )
            assert up.status_code == 200
            assert up.json()["status"] == "indexed"

            batch = client.post(
                "/api/v1/index/batch",
                json={"directory": str(ext_dir), "async_mode": False},
            )
            assert batch.status_code == 200
            assert batch.json()["indexed"] == 3
            assert embed_calls == []

            # Image search + Discover still work via pHash + DiffMask
            query_bytes = _png_bytes(_make_skin((40, 180, 90)))
            sr = client.post(
                "/api/v1/search",
                files={"file": ("query.png", query_bytes, "image/png")},
            )
            assert sr.status_code == 200
            assert sr.json()["count"] >= 2
            assert sr.json()["results"][0]["match_level"] == "confirmed"

            disc = client.get("/api/v1/discover/batches?datasource=skin&mode=confirmed")
            assert disc.status_code == 200
            assert disc.json()["count"] == 1

            assert indexer.vector_count == 0
            assert indexer.count == 5

        # Reload with include_vectors=False preserves metadata & pHash across restart
        reloaded = Indexer()
        reloaded.load(include_vectors=False)
        assert reloaded.count == 5
        assert reloaded.vector_count == 0
        disc2 = discover_similar_batches(
            datasource="skin", mode="confirmed", indexer_instance=reloaded
        )
        assert disc2["count"] == 1


def test_reenable_backfills_offline_items_with_alignment_and_missing_file_guard(monkeypatch):
    """Items added while disabled (64x32, cape, missing source) backfill without ID drift."""
    from twin.services.embedding import is_loaded, load_model

    if not is_loaded():
        load_model()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        idx_dir = tmp / "index"
        img_dir = tmp / "images"
        ext_dir = tmp / "external"
        idx_dir.mkdir()
        img_dir.mkdir()
        ext_dir.mkdir()

        # Phase 1: text search enabled -> index 1 skin with float embedding
        s_on = Settings(
            index_path=str(idx_dir),
            images_dir=str(img_dir),
            faiss_index_type="flat",
            enable_text_search=True,
        )
        _patch_settings(monkeypatch, s_on)
        indexer._indices = {ds: None for ds in indexer.KNOWN_DATASOURCES}
        indexer._binary_indices = {ds: None for ds in indexer.KNOWN_DATASOURCES}
        indexer._metadatas = {ds: [] for ds in indexer.KNOWN_DATASOURCES}
        indexer.load(include_vectors=True)

        init_skin = _make_skin((200, 30, 30))
        res_init = index_single(init_skin, "init_red.png", _png_bytes(init_skin))
        assert res_init["status"] == "indexed"
        assert indexer.vector_count == 1
        indexer.save()

        # Phase 2: restart with text search disabled -> add missing-later skin, 64x32 skin, and cape
        s_off = Settings(
            index_path=str(idx_dir),
            images_dir=str(img_dir),
            faiss_index_type="flat",
            enable_text_search=False,
        )
        _patch_settings(monkeypatch, s_off)
        indexer._indices = {ds: None for ds in indexer.KNOWN_DATASOURCES}
        indexer._binary_indices = {ds: None for ds in indexer.KNOWN_DATASOURCES}
        indexer._metadatas = {ds: [] for ds in indexer.KNOWN_DATASOURCES}
        indexer.load(include_vectors=False)

        assert indexer.count == 1
        assert indexer.vector_count == 0

        vanishing_path = ext_dir / "vanished_skin.png"
        _make_skin((10, 10, 10)).save(vanishing_path)
        _make_skin((20, 210, 60), size=(64, 32)).save(ext_dir / "offline_legacy_green.png")
        _make_cape((60, 60, 230, 255)).save(ext_dir / "offline_cape.png")
        _make_skin((240, 200, 40)).save(img_dir / "sync_yellow.png")

        b_res = index_batch(ext_dir)
        assert b_res["indexed"] == 3
        s_res = sync_images_dir()
        assert s_res["indexed"] == 1
        indexer.save()

        # Delete vanishing file before re-enable to test placeholder ID alignment guard
        vanishing_path.unlink()

        # Phase 3: restart with text search re-enabled -> backfill missing vectors
        _patch_settings(monkeypatch, s_on)
        indexer._indices = {ds: None for ds in indexer.KNOWN_DATASOURCES}
        indexer._binary_indices = {ds: None for ds in indexer.KNOWN_DATASOURCES}
        indexer._metadatas = {ds: [] for ds in indexer.KNOWN_DATASOURCES}
        indexer.load(include_vectors=True)

        assert indexer.get_vector_count("skin") == 1
        assert indexer.get_count("skin") == 4
        assert indexer.get_vector_count("cape") == 0
        assert indexer.get_count("cape") == 1
        assert indexer.get_pending_embedding_count() == 4

        bf = backfill_missing_embeddings()
        assert bf["backfilled"] == 3
        assert bf["failed"] == 1
        assert indexer.get_pending_embedding_count() == 0
        assert indexer.get_vector_count("skin") == 4
        assert indexer.get_vector_count("cape") == 1

        # Verify positional alignment & missing placeholder filtering in text search
        skin_hits = search_by_text("yellow character skin", top_k=10, datasource="skin")
        hit_names = [r["filename"] for r in skin_hits["results"]]
        assert "vanished_skin.png" not in hit_names
        assert set(hit_names) == {"init_red.png", "offline_legacy_green.png", "sync_yellow.png"}

        cape_hits = search_by_text("blue cape", top_k=5, datasource="cape")
        assert [r["filename"] for r in cape_hits["results"]] == ["offline_cape.png"]

        # Image search remains intact for both 64x64 and auto-upgraded 64x32 skins
        img_res = search(_make_skin((20, 210, 60), size=(64, 32)), top_k=5)
        assert img_res["results"][0]["filename"] == "offline_legacy_green.png"
        img_res_sync = search(_make_skin((240, 200, 40)), top_k=5)
        assert img_res_sync["results"][0]["filename"] == "sync_yellow.png"


def test_load_prefers_faiss_over_stale_metadata_only_and_rebuild_preserves_offline_meta(
    monkeypatch,
):
    """Regression test for two blocking indexer invariants:
    1. load(include_vectors=True) prefers an existing .faiss index over a metadata-only file
       when faiss_index_type differs from disk cache.
    2. rebuild() on a datasource with 0 float vectors preserves unembedded offline metadata.
    """
    import numpy as np

    with tempfile.TemporaryDirectory() as tmpdir:
        s_flat = Settings(index_path=tmpdir, faiss_index_type="flat", enable_text_search=True)
        monkeypatch.setattr("twin.services.indexer.settings", s_flat)

        idx = Indexer()
        idx.load(include_vectors=True)
        idx.add_item(
            np.ones(512, dtype=np.float32),
            {"filename": "saved_skin.png", "phash": "0000000000000001"},
            datasource="skin",
        )
        idx.save()

        # Simulate stale metadata-only file left under ivf_flat (without index.ivf_flat.faiss)
        s_ivf = Settings(index_path=tmpdir, faiss_index_type="ivf_flat", enable_text_search=True)
        monkeypatch.setattr("twin.services.indexer.settings", s_ivf)
        stale_meta = s_ivf._metadata_path_for("ivf_flat", datasource="skin")
        stale_meta.parent.mkdir(parents=True, exist_ok=True)
        stale_meta.write_text('[{"id": 0, "filename": "stale_empty.png", "phash": "0"}]')

        # load(include_vectors=True) must prefer valid flat .faiss over stale ivf_flat meta-only
        reloaded = Indexer()
        reloaded.load(include_vectors=True)
        assert reloaded.get_vector_count("skin") == 1
        assert reloaded.get_metadata(0, datasource="skin")["filename"] == "saved_skin.png"

        # Add unembedded offline items to cape (0 float vectors) and trigger global rebuild
        reloaded.add_item(
            None,
            {"filename": "offline_cape_1.png", "phash": "0000000000000002"},
            datasource="cape",
        )
        reloaded.rebuild()
        assert reloaded.get_count("cape") == 1
        assert reloaded.get_metadata(0, datasource="cape")["filename"] == "offline_cape_1.png"
        assert reloaded.get_vector_count("skin") == 1
