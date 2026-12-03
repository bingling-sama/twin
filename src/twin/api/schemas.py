"""Pydantic request/response models."""

from typing import Literal

from pydantic import BaseModel, Field

from twin.core.types import ClusterMatchLevel, DatasourceType, DiscoveryMode


# --- Search ---
class SearchResultItem(BaseModel):
    id: int
    filename: str
    distance: float = 0.0  # Recall distance (Hamming or L2)
    match_level: str  # "confirmed" | "suspected" | "none"
    stages_passed: int  # how many filter stages passed (0–3)
    dhash_distance: int = 999  # Hamming distance of dHash
    phash_distance: int = 999  # Hamming distance of pHash
    verifier_score: float = 0.0  # Verified similarity score [0.0, 1.0]
    verifier_type: str = "diffmask"  # Active verifier algorithm ("diffmask" | "ssim")
    datasource: str = "skin"  # Target datasource ("skin" | "cape")
    ssim_score: float = 0.0  # Backward-compatible alias for verifier_score
    dhash_hex: str = ""  # raw dHash hex string
    phash_hex: str = ""  # raw pHash hex string
    path: str = ""  # file path on server (empty for upload-only images)


class SearchResponse(BaseModel):
    results: list[SearchResultItem]
    count: int
    datasource: str = "skin"
    query_time_ms: float
    stages: dict = Field(default_factory=dict)


# --- Text Search ---
class TextSearchRequest(BaseModel):
    query: str = Field(..., description="Natural language search prompt", min_length=1)
    k: int | None = Field(
        default=None, description="Number of candidates to retrieve", ge=1, le=1000
    )
    datasource: str = Field(
        default="skin", description="Target datasource ('skin' or 'cape')"
    )


class TextSearchResultItem(BaseModel):
    id: int
    filename: str
    distance: float
    datasource: str = "skin"
    path: str = ""
    dhash_hex: str = ""
    phash_hex: str = ""


class TextSearchResponse(BaseModel):
    query: str
    results: list[TextSearchResultItem]
    count: int
    query_time_ms: float


# --- Batch Index Async ---
class BatchIndexAsyncResponse(BaseModel):
    status: str  # "started" | "running" | "completed" | "failed"
    task_id: str
    directory: str = ""
    total: int = 0
    indexed: int = 0
    failed: int = 0
    skipped: int = 0
    current_batch: int = 0
    total_batches: int = 0
    progress_pct: float = 0.0
    elapsed_ms: float = 0.0
    eta_ms: float = 0.0
    rate_img_per_s: float = 0.0
    time_ms: float = 0.0
    error: str | None = None


# --- Index ---
class IndexStatus(BaseModel):
    status: str  # "indexed" | "already_exists"
    id: int
    filename: str
    datasource: str = "skin"


class BatchIndexRequest(BaseModel):
    directory: str = Field(..., description="Path to directory containing images")
    async_mode: bool = Field(
        default=False, description="Run in background thread without blocking HTTP response"
    )


class BatchIndexResponse(BaseModel):
    status: str  # "completed"
    total: int
    indexed: int
    failed: int
    time_ms: float


# --- Health ---
class HealthResponse(BaseModel):
    status: str  # "ok"
    indexed_count: int
    model_loaded: bool
    index_type: str = "unknown"  # e.g. "IndexFlatL2", "IndexIVFFlat"

    # CLIP runtime
    device: str = ""  # "cuda" | "cpu" | "mps"
    model_name: str = ""  # "ViT-B-32", etc.
    gpu_name: str = ""  # GPU device name if CUDA, e.g. "NVIDIA GeForce RTX 4060"

    # Faiss runtime
    faiss_gpu_enabled: bool = False  # whether current index lives on GPU
    faiss_index_type: str = ""  # configured type from TWIN_FAISS_INDEX_TYPE

    # Deployment capabilities & backfill state
    text_search_enabled: bool = False
    backfill_running: bool = False
    pending_embeddings: int = 0

    # Configuration snapshot
    batch_size: int = 0
    auto_upgrade_enabled: bool = False
    auto_save_interval_s: int = 0


# --- Browse index ---
class IndexedItem(BaseModel):
    id: int
    filename: str
    dhash: str = ""
    path: str = ""


class IndexListResponse(BaseModel):
    items: list[IndexedItem]
    total: int
    page: int
    page_size: int


# --- Sync status ---
class SyncStatusResponse(BaseModel):
    running: bool
    total_files: int
    indexed_files: int  # indexed + skipped (both count toward progress)
    skipped_files: int
    failed_files: int
    progress_pct: float  # 0.0–100.0
    elapsed_ms: float
    eta_ms: float
    rate_img_per_s: float = 0.0  # current throughput


# --- Runtime config ---
class ConfigUpdateRequest(BaseModel):
    """Partial update — only provided fields are changed. Others stay as-is."""

    faiss_index_type: str | None = None  # "flat" | "ivf_flat" | "ivf_pq" | "hnsw"
    auto_upgrade_enabled: bool | None = None
    auto_save_interval_s: int | None = None  # 0 = disable
    batch_size: int | None = None
    top_k: int | None = None
    nprobe: int | None = None
    hnsw_ef_search: int | None = None
    dhash_threshold: int | None = None
    phash_threshold: int | None = None
    ssim_threshold: float | None = None


class ConfigResponse(BaseModel):
    enable_text_search: bool = False
    faiss_index_type: str
    auto_upgrade_enabled: bool
    auto_save_interval_s: int
    batch_size: int
    top_k: int
    nprobe: int
    hnsw_ef_search: int
    dhash_threshold: int
    phash_threshold: int
    ssim_threshold: float


# --- Error ---
class ErrorResponse(BaseModel):
    detail: str


# --- Seedless Discovery ---
VerifierType = Literal["DiffMaskVerifier", "SSIMVerifier"]


class DiscoverRecallStage(BaseModel):
    probes_evaluated: int = 0
    candidates_recalled: int = 0
    elapsed_ms: float = 0.0


class DiscoverIoStage(BaseModel):
    images_loaded: int = 0
    elapsed_ms: float = 0.0


class DiscoverVerifyStage(BaseModel):
    verifier: VerifierType = "DiffMaskVerifier"
    pairs_verified: int = 0
    batches_formed: int = 0
    elapsed_ms: float = 0.0


class DiscoverStages(BaseModel):
    recall: DiscoverRecallStage = Field(default_factory=DiscoverRecallStage)
    io_load: DiscoverIoStage = Field(default_factory=DiscoverIoStage)
    verify: DiscoverVerifyStage = Field(default_factory=DiscoverVerifyStage)


class DiscoveredMemberItem(BaseModel):
    id: int
    filename: str
    datasource: DatasourceType = "skin"
    dhash_distance: int = 0
    phash_distance: int = 0
    verifier_score: float = 0.0
    diff_ratio: float = 0.0
    match_level: ClusterMatchLevel = "confirmed"
    path: str = ""


class SimilarBatchItem(BaseModel):
    batch_id: int
    size: int
    mode: DiscoveryMode | None = None
    datasource: DatasourceType = "skin"
    seed: DiscoveredMemberItem
    members: list[DiscoveredMemberItem]
    max_diff_ratio: float = 0.0


class DiscoverResponse(BaseModel):
    batches: list[SimilarBatchItem]
    count: int
    total_probes: int
    query_time_ms: float
    datasource: DatasourceType = "skin"
    mode: DiscoveryMode | None = None
    max_diff_ratio: float = 0.05
    max_hamming: int = 4
    stages: DiscoverStages = Field(default_factory=DiscoverStages)
