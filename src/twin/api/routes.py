"""API route definitions — thin HTTP handlers that delegate to services."""

import asyncio
import json
import logging
from io import BytesIO
from pathlib import Path
from typing import Callable

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from PIL import Image

from twin.api.schemas import (
    BatchIndexAsyncResponse,
    BatchIndexRequest,
    BatchIndexResponse,
    ConfigResponse,
    ConfigUpdateRequest,
    DatasourceType,
    DiscoverResponse,
    DiscoveryMode,
    ErrorResponse,
    HealthResponse,
    IndexListResponse,
    IndexStatus,
    SearchResponse,
    SyncStatusResponse,
    TextSearchRequest,
    TextSearchResponse,
)
from twin.core.config import settings
from twin.core.types import SeedStrategy
from twin.services.cluster import discover_similar_batches
from twin.services.embedding import (
    get_device,
    get_gpu_name,
    get_model_name,
    is_loaded,
)
from twin.services.index_service import (
    get_backfill_status,
    get_batch_status,
    get_task_status,
    index_batch,
    index_batch_async,
    index_single,
)
from twin.services.indexer import indexer
from twin.services.search import search, search_by_text
from twin.services.sync import get_sync_status

logger = logging.getLogger(__name__)
router = APIRouter()

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _validate_image(filename: str, content: bytes) -> Image.Image:
    """Validate uploaded content is a readable image, return RGB PIL Image."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image format: {ext}. "
            f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )
    try:
        image = Image.open(BytesIO(content))
        image.load()
        return image.convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid or corrupt image file")


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------
@router.get("/health", response_model=HealthResponse)
def health():
    backfill = get_backfill_status()
    return HealthResponse(
        status="ok",
        indexed_count=indexer.count,
        model_loaded=is_loaded(),
        index_type=indexer.index_type_name,
        # Active model runtime
        device=get_device(),
        model_name=get_model_name(),
        gpu_name=get_gpu_name(),
        # Faiss runtime
        faiss_gpu_enabled=indexer.faiss_gpu_enabled,
        faiss_index_type=settings.faiss_index_type,
        # Deployment capabilities & backfill state
        text_search_enabled=settings.enable_text_search,
        backfill_running=backfill["running"],
        pending_embeddings=indexer.get_pending_embedding_count(),
        # Config snapshot
        batch_size=settings.batch_size,
        auto_upgrade_enabled=settings.faiss_auto_upgrade,
        auto_save_interval_s=settings.auto_save_interval,
    )


# ---------------------------------------------------------------------------
# Sync status
# ---------------------------------------------------------------------------
@router.get("/sync/status", response_model=SyncStatusResponse)
def sync_status():
    """Report background sync progress, ETA, and completion status."""
    return get_sync_status()


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------
@router.post(
    "/search",
    response_model=SearchResponse,
    responses={400: {"model": ErrorResponse}},
)
def search_endpoint(file: UploadFile = File(...)):
    """Upload an image and find similar/duplicate images in the index."""
    content = file.file.read()
    image = _validate_image(file.filename or "unknown", content)
    result = search(image)
    return SearchResponse(**result)


@router.post(
    "/search/text",
    response_model=TextSearchResponse,
    responses={
        400: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
    },
)
def search_text_endpoint(body: TextSearchRequest):
    """Search for images using a natural language text query via CLIP."""
    if not settings.enable_text_search:
        raise HTTPException(
            status_code=403,
            detail=(
                "Text search is disabled on this server. "
                "Set TWIN_ENABLE_TEXT_SEARCH=true to enable."
            ),
        )
    try:
        result = search_by_text(body.query, body.k, datasource=body.datasource)
        return TextSearchResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error("Text search failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e)) from e


# ---------------------------------------------------------------------------
# Index (single)
# ---------------------------------------------------------------------------
@router.post(
    "/index",
    response_model=IndexStatus,
    responses={400: {"model": ErrorResponse}},
)
def index_endpoint(file: UploadFile = File(...)):
    """Upload a single image to the index."""
    content = file.file.read()
    image = _validate_image(file.filename or "unknown", content)
    try:
        result = index_single(image, file.filename or "unknown", content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return IndexStatus(**result)


# ---------------------------------------------------------------------------
# Index (batch — from directory)
# ---------------------------------------------------------------------------
@router.post(
    "/index/batch",
    response_model=BatchIndexResponse | BatchIndexAsyncResponse,
    responses={400: {"model": ErrorResponse}},
)
def index_batch_endpoint(
    body: BatchIndexRequest,
    async_mode: bool | None = Query(default=None, description="Override async mode"),
):
    """Index all images in a given directory on disk."""
    use_async = body.async_mode if async_mode is None else async_mode
    if use_async:
        try:
            task_id = index_batch_async(body.directory)
            return BatchIndexAsyncResponse(
                status="started",
                task_id=task_id,
                directory=body.directory,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    try:
        result = index_batch(body.directory)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return BatchIndexResponse(**result)


@router.get("/index/batch/status")
def batch_status_endpoint():
    """Return live progress of the currently running batch index operation."""
    return get_batch_status()


@router.get(
    "/index/batch/status/{task_id}",
    response_model=BatchIndexAsyncResponse,
    responses={404: {"model": ErrorResponse}},
)
def batch_task_status_endpoint(task_id: str):
    """Return status and progress for a specific background batch indexing task."""
    status = get_task_status(task_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"Task not found: {task_id}")
    return BatchIndexAsyncResponse(**status)


@router.get("/index/rebuild/status")
def rebuild_status_endpoint():
    """Return live progress of the currently running index rebuild operation."""
    return indexer.rebuild_status


# ---------------------------------------------------------------------------
# SSE streaming helpers
# ---------------------------------------------------------------------------
async def _sse_stream(
    get_state: Callable[[], dict],
    is_done: Callable[[dict], bool],
    interval: float = 0.3,
):
    """Generic SSE generator — yields state changes until done.

    Polls get_state() every *interval* seconds and yields an SSE event
    whenever the JSON-serialized state differs from the last sent value.
    Sends a final ``event: done`` when is_done(state) returns True.
    """
    last_payload = ""
    while True:
        await asyncio.sleep(interval)
        try:
            state = get_state()
        except Exception:
            continue

        payload = json.dumps(state, ensure_ascii=False)
        if payload == last_payload:
            continue  # unchanged — skip

        last_payload = payload
        yield f"data: {payload}\n\n"

        if is_done(state):
            yield "event: done\ndata: {}\n\n"
            return


# ---------------------------------------------------------------------------
# SSE endpoints
# ---------------------------------------------------------------------------
@router.get("/sync/status/stream")
async def sync_status_stream():
    """SSE stream of sync progress. Connects once, pushes updates."""
    return StreamingResponse(
        _sse_stream(
            get_state=get_sync_status,
            is_done=lambda s: not s["running"],
            interval=0.5,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/index/batch/status/stream")
async def batch_status_stream():
    """SSE stream of batch indexing progress."""
    return StreamingResponse(
        _sse_stream(
            get_state=get_batch_status,
            is_done=lambda s: not s["running"],
            interval=0.3,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/index/batch/status/{task_id}/stream")
async def batch_task_status_stream(task_id: str):
    """SSE stream of batch indexing progress for a specific task."""
    return StreamingResponse(
        _sse_stream(
            get_state=lambda: get_task_status(task_id)
            or {"status": "failed", "error": f"Task not found: {task_id}"},
            is_done=lambda s: s.get("status") in ("completed", "failed"),
            interval=0.3,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/index/rebuild/status/stream")
async def rebuild_status_stream():
    """SSE stream of index rebuild progress."""
    return StreamingResponse(
        _sse_stream(
            get_state=lambda: indexer.rebuild_status,
            is_done=lambda s: not s["running"],
            interval=0.3,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# GPU toggle
# ---------------------------------------------------------------------------
@router.post("/index/gpu")
def set_gpu_endpoint(body: dict = None):
    """Enable or disable GPU acceleration for the Faiss index.

    Body: {"enabled": true} or {"enabled": false}
    HNSW indices are CPU-only — GPU is not available for them.
    """
    if not settings.enable_text_search:
        return {
            "status": "skipped",
            "reason": "text search is disabled (TWIN_ENABLE_TEXT_SEARCH=false)",
        }
    body = body or {}
    enabled = body.get("enabled", True)
    return indexer.set_gpu_enabled(enabled)


# ---------------------------------------------------------------------------
# Train index (IVF upgrade)
# ---------------------------------------------------------------------------
@router.post("/index/train")
def train_index_endpoint():
    """Train/upgrade the Faiss index from Flat to IVF for faster search."""
    if not settings.enable_text_search:
        return {
            "status": "skipped",
            "reason": "text search is disabled (TWIN_ENABLE_TEXT_SEARCH=false)",
        }
    return indexer.train_index()


# ---------------------------------------------------------------------------
# Runtime config
# ---------------------------------------------------------------------------
@router.get("/config", response_model=ConfigResponse)
def get_config():
    """Return current runtime configuration."""
    return ConfigResponse(
        enable_text_search=settings.enable_text_search,
        faiss_index_type=settings.faiss_index_type,
        auto_upgrade_enabled=settings.faiss_auto_upgrade,
        auto_save_interval_s=settings.auto_save_interval,
        batch_size=settings.batch_size,
        top_k=settings.top_k,
        nprobe=settings.faiss_nprobe,
        hnsw_ef_search=settings.faiss_hnsw_ef_search,
        dhash_threshold=settings.dhash_threshold,
        phash_threshold=settings.phash_threshold,
        ssim_threshold=settings.ssim_threshold,
    )


@router.patch("/config", response_model=ConfigResponse)
def update_config(body: ConfigUpdateRequest):
    """Update runtime configuration. Returns the full config after update.

    Special handling:
    - faiss_index_type change clears and rebuilds the index (destructive).
    - auto_save_interval_s change restarts the background save thread.
    """
    needs_rebuild = False
    restart_autosave = False

    if body.faiss_index_type is not None and body.faiss_index_type != settings.faiss_index_type:
        if not settings.enable_text_search:
            raise HTTPException(
                status_code=400,
                detail="Cannot switch Faiss float index type while TWIN_ENABLE_TEXT_SEARCH=false.",
            )
        if body.faiss_index_type not in ("flat", "ivf_flat", "ivf_pq", "hnsw"):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Invalid index type: {body.faiss_index_type}. "
                    "Must be flat, ivf_flat, ivf_pq, or hnsw."
                ),
            )
        settings.faiss_index_type = body.faiss_index_type
        needs_rebuild = True

    if body.auto_upgrade_enabled is not None:
        settings.faiss_auto_upgrade = body.auto_upgrade_enabled

    if body.auto_save_interval_s is not None:
        if body.auto_save_interval_s < 0:
            raise HTTPException(status_code=400, detail="auto_save_interval_s must be >= 0")
        settings.auto_save_interval = body.auto_save_interval_s
        restart_autosave = True

    if body.batch_size is not None:
        if body.batch_size < 1:
            raise HTTPException(status_code=400, detail="batch_size must be >= 1")
        settings.batch_size = body.batch_size

    if body.top_k is not None:
        if body.top_k < 1:
            raise HTTPException(status_code=400, detail="top_k must be >= 1")
        settings.top_k = body.top_k

    if body.nprobe is not None:
        if body.nprobe < 1:
            raise HTTPException(status_code=400, detail="nprobe must be >= 1")
        settings.faiss_nprobe = body.nprobe

    if body.hnsw_ef_search is not None:
        if body.hnsw_ef_search < 1:
            raise HTTPException(status_code=400, detail="hnsw_ef_search must be >= 1")
        settings.faiss_hnsw_ef_search = body.hnsw_ef_search

    if body.dhash_threshold is not None:
        settings.dhash_threshold = body.dhash_threshold

    if body.phash_threshold is not None:
        settings.phash_threshold = body.phash_threshold

    if body.ssim_threshold is not None:
        settings.ssim_threshold = body.ssim_threshold

    # Rebuild index if type changed (preserves data)
    if needs_rebuild:
        logger.info("Index type changed to %s — rebuilding index", settings.faiss_index_type)
        indexer.rebuild()

    # Restart auto-save with new interval
    if restart_autosave:
        indexer.stop_auto_save()
        indexer.start_auto_save()

    return get_config()


# ---------------------------------------------------------------------------
# Delete index
# ---------------------------------------------------------------------------
@router.delete("/index")
def clear_index_endpoint():
    """Clear the entire index (in-memory and on-disk)."""
    indexer.clear()
    return {"status": "cleared"}


# ---------------------------------------------------------------------------
# Browse index
# ---------------------------------------------------------------------------
@router.get("/index", response_model=IndexListResponse)
def list_index_endpoint(
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
):
    """Paginated listing of all indexed images."""
    return indexer.list_items(page=page, page_size=page_size)


# ---------------------------------------------------------------------------
# Serve images
# ---------------------------------------------------------------------------
@router.get("/images/{filename}")
def serve_image(
    filename: str,
    datasource: DatasourceType | None = Query(default=None),
    id: int | None = Query(default=None, ge=0),
):
    """Serve an image file from the index or images directory."""
    if Path(filename).name != filename or filename in (".", ".."):
        raise HTTPException(status_code=400, detail="Invalid filename")
    file_path = indexer.resolve_image_path(filename, datasource=datasource, item_id=id)
    if file_path is None:
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(file_path)


# ---------------------------------------------------------------------------
# Seedless Discovery
# ---------------------------------------------------------------------------
@router.get(
    "/discover/batches",
    response_model=DiscoverResponse,
    summary="Discover batches of similar textures without an input seed",
    tags=["Discovery"],
)
def get_discovered_batches(
    datasource: DatasourceType = Query(
        default="skin", description="Target datasource ('skin' or 'cape')"
    ),
    max_batches: int = Query(default=5, ge=1, le=50, description="Max batches to return"),
    batch_size: int = Query(default=5, ge=2, le=20, description="Max cluster size per batch"),
    max_diff_ratio: float | None = Query(
        default=None,
        ge=0.0,
        le=1.0,
        description="Max pixel differing ratio [0.0, 1.0] for DiffMask verification",
    ),
    max_hamming: int | None = Query(
        default=None,
        ge=0,
        le=64,
        description="Max 64-bit pHash Hamming distance for binary recall",
    ),
    mode: DiscoveryMode | None = Query(
        default=None,
        deprecated=True,
        description="Legacy preset ('confirmed' or 'variants'); prefer max_diff_ratio/max_hamming",
    ),
    max_probes: int = Query(default=200, ge=1, le=1000, description="Max exploration attempts"),
    seed_strategy: SeedStrategy = Query(
        default="random",
        description="Seed selection strategy ('random' or 'sequential')",
    ),
) -> DiscoverResponse:
    """Discover batches of mutually similar or duplicate textures in the index."""
    res = discover_similar_batches(
        datasource=datasource,
        max_batches=max_batches,
        batch_size=batch_size,
        max_diff_ratio=max_diff_ratio,
        max_hamming=max_hamming,
        mode=mode,
        max_probes=max_probes,
        seed_strategy=seed_strategy,
    )
    return DiscoverResponse(**res)
