"""Tests for API routes — thin HTTP handlers with edge cases."""

from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from twin.main import app
from twin.services.indexer import indexer

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def client():
    """Session-scoped TestClient — model loads once."""
    from twin.core.config import settings

    if settings.images_path.exists():
        for p in settings.images_path.iterdir():
            if p.is_file():
                try:
                    p.unlink()
                except Exception:
                    pass
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def _clear_index():
    """Reset index state and images directory between tests."""
    from twin.core.config import settings

    indexer.clear()
    if settings.images_path.exists():
        for p in settings.images_path.iterdir():
            if p.is_file():
                try:
                    p.unlink()
                except Exception:
                    pass
    yield
    indexer.clear()
    if settings.images_path.exists():
        for p in settings.images_path.iterdir():
            if p.is_file():
                try:
                    p.unlink()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# serve_image
# ---------------------------------------------------------------------------
def test_serve_image_not_found(client):
    """Requesting a non-existent image returns 404."""
    resp = client.get("/api/v1/images/nonexistent_file.png")
    assert resp.status_code == 404
    assert resp.json()["detail"] == "Image not found"


def test_serve_image_found(client):
    """An uploaded image can be served back."""
    with open(FIXTURES / "red.png", "rb") as f:
        client.post(
            "/api/v1/index",
            files={"file": ("red.png", f, "image/png")},
        )

    resp = client.get("/api/v1/images/red.png")
    assert resp.status_code == 200
    assert int(resp.headers.get("content-length", "0")) > 0


def test_serve_image_from_external_batch_directory(client, tmp_path):
    """Create valid 64x64 RGBA PNG in a tmp_path subdir (outside settings.images_path),
    index via POST /api/v1/index/batch, verify GET /api/v1/images/{filename}?datasource=skin&id=0
    and ?datasource=skin return 200 with exact file bytes.
    """
    skin_dir = tmp_path / "skins"
    skin_dir.mkdir()
    img_path = skin_dir / "skin0.png"
    img = Image.new("RGBA", (64, 64), (255, 0, 0, 255))
    img.save(img_path)
    expected_bytes = img_path.read_bytes()

    # Index batch with datasource skin
    resp = client.post(
        "/api/v1/index/batch",
        json={"directory": str(skin_dir), "datasource": "skin"},
    )
    assert resp.status_code == 200

    # Test with ?datasource=skin&id=0
    r1 = client.get("/api/v1/images/skin0.png?datasource=skin&id=0")
    assert r1.status_code == 200
    assert r1.content == expected_bytes

    # Test with ?datasource=skin
    r2 = client.get("/api/v1/images/skin0.png?datasource=skin")
    assert r2.status_code == 200
    assert r2.content == expected_bytes


def test_serve_image_cross_datasource_same_filename(client, tmp_path):
    """Create a 64x64 skin shared.png in tmp_path/skins and 64x32 cape shared.png
    in tmp_path/capes with distinct bytes, batch-index both, verify ?datasource=skin
    returns skin bytes, ?datasource=cape returns cape bytes, and requesting a skin-only
    file with ?datasource=cape returns 404.
    """
    skins_dir = tmp_path / "skins"
    skins_dir.mkdir()
    skin_img = Image.new("RGBA", (64, 64), (255, 0, 0, 255))
    skin_path = skins_dir / "shared.png"
    skin_img.save(skin_path)
    skin_bytes = skin_path.read_bytes()

    capes_dir = tmp_path / "capes"
    capes_dir.mkdir()
    cape_img = Image.new("RGBA", (64, 32), (0, 0, 0, 0))
    # Paint valid cape region [0..22, 0..17] so classifier categorizes it as CAPE
    for y in range(17):
        for x in range(22):
            cape_img.putpixel((x, y), (0, 255, 0, 255))
    cape_path = capes_dir / "shared.png"
    cape_img.save(cape_path)
    cape_bytes = cape_path.read_bytes()

    # Index both batches (auto-classified into skin and cape datasources)
    r_skin = client.post(
        "/api/v1/index/batch",
        json={"directory": str(skins_dir)},
    )
    assert r_skin.status_code == 200
    assert r_skin.json()["indexed"] == 1

    r_cape = client.post(
        "/api/v1/index/batch",
        json={"directory": str(capes_dir)},
    )
    assert r_cape.status_code == 200
    assert r_cape.json()["indexed"] == 1

    # Verify ?datasource=skin returns skin bytes
    resp_skin = client.get("/api/v1/images/shared.png?datasource=skin")
    assert resp_skin.status_code == 200
    assert resp_skin.content == skin_bytes

    # Verify ?datasource=cape returns cape bytes
    resp_cape = client.get("/api/v1/images/shared.png?datasource=cape")
    assert resp_cape.status_code == 200
    assert resp_cape.content == cape_bytes

    # Create skin-only file in skins (not indexed in cape) and request with ?datasource=cape -> 404
    skin_only = skins_dir / "skin_only.png"
    Image.new("RGBA", (64, 64), (0, 0, 255, 255)).save(skin_only)
    client.post(
        "/api/v1/index/batch",
        json={"directory": str(skins_dir), "datasource": "skin"},
    )
    resp_not_found = client.get("/api/v1/images/skin_only.png?datasource=cape")
    assert resp_not_found.status_code == 404


def test_serve_image_id_filename_mismatch_prevents_drift(client, tmp_path):
    """Batch-index two skins (a.png id 0, b.png id 1), verify requesting
    /api/v1/images/nonexistent.png?datasource=skin&id=0 returns 404 (not a.png),
    and requesting /api/v1/images/b.png?datasource=skin&id=0 returns b.png bytes.
    """
    skins_dir = tmp_path / "skins"
    skins_dir.mkdir()
    img_a = Image.new("RGBA", (64, 64), (255, 0, 0, 255))
    path_a = skins_dir / "a.png"
    img_a.save(path_a)

    img_b = Image.new("RGBA", (64, 64), (0, 255, 0, 255))
    path_b = skins_dir / "b.png"
    img_b.save(path_b)
    bytes_b = path_b.read_bytes()

    client.post(
        "/api/v1/index/batch",
        json={"directory": str(skins_dir), "datasource": "skin"},
    )

    # Requesting nonexistent.png with id=0 returns 404 (not a.png)
    resp_nonexistent = client.get("/api/v1/images/nonexistent.png?datasource=skin&id=0")
    assert resp_nonexistent.status_code == 404

    # Requesting b.png with id=0 should return b.png bytes via fallback scan (not a.png!)
    resp_b = client.get("/api/v1/images/b.png?datasource=skin&id=0")
    assert resp_b.status_code == 200
    assert resp_b.content == bytes_b


def test_serve_image_rejects_traversal(client):
    """Verify encoded traversal e.g. ..%2Fsecret.png or .. returns 400 or 404."""
    resp1 = client.get("/api/v1/images/..%2Fsecret.png")
    assert resp1.status_code in (400, 404)

    resp2 = client.get("/api/v1/images/..")
    assert resp2.status_code in (400, 404)


# ---------------------------------------------------------------------------
# index/batch — ValueError handling
# ---------------------------------------------------------------------------
def test_index_batch_invalid_directory(client):
    """Batch indexing a non-existent directory returns 400."""
    resp = client.post(
        "/api/v1/index/batch",
        json={"directory": "/tmp/does_not_exist_xyz_batch"},
    )
    assert resp.status_code == 400
    assert "Not a directory" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# list_index — pagination
# ---------------------------------------------------------------------------
def test_list_index_pagination(client):
    """Paginated listing returns correct page/page_size/total."""
    # Upload 3 images
    for name in ("red.png", "blue.png", "red_variant.png"):
        with open(FIXTURES / name, "rb") as f:
            client.post(
                "/api/v1/index",
                files={"file": (name, f, "image/png")},
            )

    # Page 1, size 2
    resp = client.get("/api/v1/index?page=1&page_size=2")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 3
    assert data["page"] == 1
    assert data["page_size"] == 2
    assert len(data["items"]) == 2

    # Page 2 should have 1 remaining item
    resp = client.get("/api/v1/index?page=2&page_size=2")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["items"]) == 1


def test_list_index_empty(client):
    """Listing an empty index returns total=0 and empty items."""
    resp = client.get("/api/v1/index")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 0
    assert data["items"] == []


# ---------------------------------------------------------------------------
# _validate_image — corrupt content with valid extension
# ---------------------------------------------------------------------------
def test_validate_corrupt_image(client):
    """Upload a file with .png extension but invalid content returns 400."""
    resp = client.post(
        "/api/v1/index",
        files={"file": ("corrupt.png", b"this is not a PNG file", "image/png")},
    )
    assert resp.status_code == 400
    assert "Invalid or corrupt image" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# _validate_image — unsupported extension
# ---------------------------------------------------------------------------
def test_validate_unsupported_extension(client):
    """Upload a .gif file returns 400 (gif not in allowed list)."""
    # Create a minimal valid GIF
    buf = BytesIO()
    img = Image.new("RGB", (10, 10), color="red")
    img.save(buf, format="GIF")
    buf.seek(0)

    resp = client.post(
        "/api/v1/index",
        files={"file": ("anim.gif", buf.read(), "image/gif")},
    )
    assert resp.status_code == 400
    assert "Unsupported image format" in resp.json()["detail"]


def test_index_unrecognized_texture_format(client):
    """Upload a PNG with non-Minecraft dimensions (e.g. 50x50) returns 400."""
    buf = BytesIO()
    img = Image.new("RGBA", (50, 50), color="blue")
    img.save(buf, format="PNG")
    buf.seek(0)

    resp = client.post(
        "/api/v1/index",
        files={"file": ("invalid_size.png", buf.read(), "image/png")},
    )
    assert resp.status_code == 400
    assert "unrecognized Minecraft texture format" in resp.json()["detail"]



# ---------------------------------------------------------------------------
# Text Search endpoint
# ---------------------------------------------------------------------------
def test_text_search_disabled_returns_403(client, monkeypatch):
    """POST /search/text returns 403 when TWIN_ENABLE_TEXT_SEARCH is false."""
    from twin.core.config import settings

    monkeypatch.setattr(settings, "enable_text_search", False)
    resp = client.post(
        "/api/v1/search/text",
        json={"query": "a red square", "k": 2},
    )
    assert resp.status_code == 403
    assert "TWIN_ENABLE_TEXT_SEARCH" in resp.json()["detail"]


def test_text_search_endpoint(client, monkeypatch):
    """search/text returns ranked candidate images when enabled."""
    from twin.core.config import settings
    from twin.services.embedding import is_loaded, load_model

    monkeypatch.setattr(settings, "enable_text_search", True)
    if not is_loaded():
        load_model()

    # Index red and blue
    with open(FIXTURES / "red.png", "rb") as f:
        client.post("/api/v1/index", files={"file": ("red.png", f, "image/png")})
    with open(FIXTURES / "blue.png", "rb") as f:
        client.post("/api/v1/index", files={"file": ("blue.png", f, "image/png")})

    resp = client.post(
        "/api/v1/search/text",
        json={"query": "a red square", "k": 2},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["query"] == "a red square"
    assert data["count"] == 2
    assert len(data["results"]) == 2
    assert data["results"][0]["filename"] in ("red.png", "blue.png")


def test_text_search_with_datasource_endpoint(client, monkeypatch):
    """POST /search/text with datasource='cape' retrieves from cape index."""
    import numpy as np

    from twin.core.config import settings
    from twin.services.embedding import is_loaded, load_model
    from twin.services.indexer import indexer

    monkeypatch.setattr(settings, "enable_text_search", True)
    if not is_loaded():
        load_model()

    vec = np.zeros(512, dtype=np.float32)
    meta = {
        "filename": "custom_cape.png",
        "path": "/tmp/custom_cape.png",
        "dhash": "000",
        "phash": "000",
    }
    indexer.add_item(vec, meta, datasource="cape")

    resp = client.post(
        "/api/v1/search/text",
        json={"query": "a glowing red cape", "k": 1, "datasource": "cape"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    assert data["results"][0]["filename"] == "custom_cape.png"
    assert data["results"][0]["datasource"] == "cape"


# ---------------------------------------------------------------------------
# Async Batch Indexing endpoint
# ---------------------------------------------------------------------------
def test_async_batch_index_endpoint(client, tmp_path):
    """POST /index/batch with async_mode=True returns task_id and tracking status."""
    import time

    # Copy fixture image to tmp dir
    img = Image.open(FIXTURES / "red.png")
    img.save(tmp_path / "test_async_red.png")

    resp = client.post(
        "/api/v1/index/batch",
        json={"directory": str(tmp_path), "async_mode": True},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] in ("started", "running", "completed")
    task_id = data["task_id"]
    assert task_id

    # Poll status
    for _ in range(30):
        s_resp = client.get(f"/api/v1/index/batch/status/{task_id}")
        assert s_resp.status_code == 200
        s_data = s_resp.json()
        if s_data["status"] == "completed":
            break
        time.sleep(0.1)

    assert s_data["status"] == "completed"
    assert s_data["indexed"] == 1


def test_text_search_dinov2_guard_returns_400(client, monkeypatch):
    """POST /search/text returns 400 when active model is vision-only (DINOv2)."""
    import twin.services.embedding as emb
    from twin.core.config import settings

    monkeypatch.setattr(settings, "enable_text_search", True)
    monkeypatch.setattr(emb, "_active_model_type", "dinov2")

    resp = client.post(
        "/api/v1/search/text",
        json={"query": "a red car", "k": 5},
    )
    assert resp.status_code == 400
    assert "vision-only" in resp.json()["detail"]


def test_async_batch_index_task_sse_stream(client, tmp_path):
    """GET /index/batch/status/{task_id}/stream streams task progress and concludes."""
    img = Image.open(FIXTURES / "red.png")
    img.save(tmp_path / "test_async_stream.png")

    resp = client.post(
        "/api/v1/index/batch",
        json={"directory": str(tmp_path), "async_mode": True},
    )
    assert resp.status_code == 200
    task_id = resp.json()["task_id"]

    # Connect to task SSE stream
    with client.stream("GET", f"/api/v1/index/batch/status/{task_id}/stream") as stream:
        assert stream.status_code == 200
        events = []
        for line in stream.iter_lines():
            if line.startswith("data:"):
                events.append(line)
            if "event: done" in line:
                break
        assert len(events) >= 1

