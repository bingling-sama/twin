"""Seedless Similar Texture Discovery via Greedy Leader Elimination.

Discovers batches of mutually similar or duplicate Minecraft textures across
indexed assets without requiring an input query image.

Core Algorithm: Greedy Leader Dynamic Elimination
1. Maintains an unvisited pool of indexed asset IDs.
2. Selects pivot seed (supports random or sequential strategy).
3. Recalls nearest neighbors via Faiss binary perceptual hash index (IndexBinaryFlat)
   with adaptive expansion to prevent recall starvation from eliminated nodes.
4. Loads images in parallel via load_images() with deduplicated paths and local cache.
5. Verifies candidate similarity against seed using DiffMaskVerifier.
6. If cluster size >= 2 (seed + >= 1 verified neighbors):
   - Constructs a SimilarBatchItem.
   - Eliminates all cluster members from unvisited pool (prevents transitivity collapse).
   - Immediately breaks if max_batches is satisfied (prevents probe inflation).
7. Repeats until requested max_batches reached or unvisited pool / max_probes exhausted.
8. Returns batches with detailed stage-level telemetry metrics (Show your work).
"""

from __future__ import annotations

import logging
import random
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from twin.core.config import settings
from twin.core.types import DatasourceType, DiscoveryMode, SeedStrategy
from twin.services.hasher import hamming_distance
from twin.services.indexer import Indexer, indexer
from twin.services.verifiers import DiffMaskVerifier, PreparedDiffTexture
from twin.utils.image import load_images

logger = logging.getLogger(__name__)


_MAX_PREP_CACHE_ENTRIES = 256
_MAX_PREP_CACHE_PIXELS = 256 * 256


def _cache_get(
    cache: OrderedDict[str, PreparedDiffTexture], path: str
) -> PreparedDiffTexture | None:
    prep = cache.get(path)
    if prep is not None:
        cache.move_to_end(path)
    return prep


def _cache_put(
    cache: OrderedDict[str, PreparedDiffTexture], path: str, prep: PreparedDiffTexture
) -> None:
    # Skip caching ultra-HD textures (e.g., 1024x1024+) so memory remains bounded.
    if prep.width * prep.height > _MAX_PREP_CACHE_PIXELS:
        return
    cache[path] = prep
    cache.move_to_end(path)
    if len(cache) > _MAX_PREP_CACHE_ENTRIES:
        cache.popitem(last=False)


def _resolve_thresholds(
    mode: DiscoveryMode | None,
    max_diff_ratio: float | None,
    max_hamming: int | None,
) -> tuple[float, int]:
    """Resolve pixel diff ratio and pHash Hamming radius from explicit params or legacy mode."""
    if mode is not None and mode not in ("confirmed", "variants"):
        raise ValueError(
            f"Unsupported discovery mode: '{mode}'. Must be 'confirmed' or 'variants'."
        )
    if max_diff_ratio is not None and not (0.0 <= max_diff_ratio <= 1.0):
        raise ValueError(f"max_diff_ratio must be in [0.0, 1.0], got {max_diff_ratio}.")
    if max_hamming is not None and not (0 <= max_hamming <= 64):
        raise ValueError(f"max_hamming must be in [0, 64], got {max_hamming}.")

    if mode is not None:
        mode_defaults = {
            "confirmed": (
                settings.discover_confirmed_diff_ratio,
                settings.discover_confirmed_hamming,
            ),
            "variants": (
                settings.discover_variants_diff_ratio,
                settings.discover_variants_hamming,
            ),
        }
        default_diff, default_hamming = mode_defaults[mode]
        resolved_diff = float(max_diff_ratio) if max_diff_ratio is not None else default_diff
        resolved_hamming = int(max_hamming) if max_hamming is not None else default_hamming
        return resolved_diff, resolved_hamming

    # Unified parameter-driven path (mode is None)
    resolved_diff = (
        float(max_diff_ratio)
        if max_diff_ratio is not None
        else settings.discover_confirmed_diff_ratio
    )
    if max_hamming is not None:
        resolved_hamming = int(max_hamming)
    elif resolved_diff <= 0.10:
        resolved_hamming = 4
    elif resolved_diff <= 0.25:
        resolved_hamming = 8
    else:
        resolved_hamming = 12
    return resolved_diff, resolved_hamming


def _build_discover_response(
    batches: list[dict[str, Any]],
    probes: int,
    elapsed_ms: float,
    datasource: str,
    max_diff_ratio: float,
    max_hamming: int,
    mode: str | None,
    stages: dict[str, Any],
) -> dict[str, Any]:
    """Construct a uniform discovery response dictionary."""
    return {
        "batches": batches,
        "count": len(batches),
        "total_probes": probes,
        "query_time_ms": elapsed_ms,
        "datasource": datasource,
        "mode": mode,
        "max_diff_ratio": max_diff_ratio,
        "max_hamming": max_hamming,
        "stages": stages,
    }


def discover_similar_batches(
    datasource: DatasourceType = "skin",
    max_batches: int = 5,
    batch_size: int = 5,
    mode: DiscoveryMode | None = None,
    max_probes: int = 200,
    seed_strategy: SeedStrategy = "random",
    indexer_instance: Indexer | None = None,
    random_seed: int | None = None,
    *,
    max_diff_ratio: float | None = None,
    max_hamming: int | None = None,
) -> dict[str, Any]:
    """Discover batches of similar textures without an input seed image.

    Args:
        datasource: Datasource partition ("skin" or "cape").
        max_batches: Maximum number of batches to return.
        batch_size: Maximum total size of each batch (seed + peers).
        mode: Optional legacy preset ("confirmed" or "variants"). Prefer max_diff_ratio/max_hamming.
        max_probes: Maximum number of seed exploration attempts.
        seed_strategy: "random" or "sequential".
        indexer_instance: Optional Indexer instance. If None, uses global singleton.
        random_seed: Optional PRNG seed for deterministic candidate shuffling.
        max_diff_ratio: Max allowed DiffMask differing pixel ratio [0.0, 1.0].
        max_hamming: Max 64-bit pHash Hamming distance for binary recall [0, 64].

    Returns:
        Dictionary containing discovered batches, count, probes, performance metrics,
        and stage-level telemetry.
    """
    if datasource not in ("skin", "cape"):
        raise ValueError(
            f"Unsupported datasource: '{datasource}'. Must be 'skin' or 'cape'."
        )
    resolved_diff, resolved_hamming = _resolve_thresholds(mode, max_diff_ratio, max_hamming)
    if seed_strategy not in ("random", "sequential"):
        raise ValueError(
            f"Unsupported seed strategy: '{seed_strategy}'. Must be 'random' or 'sequential'."
        )
    if batch_size < 2:
        raise ValueError(f"batch_size must be >= 2, got {batch_size}.")
    if max_batches < 1:
        raise ValueError(f"max_batches must be >= 1, got {max_batches}.")
    if max_probes < 1:
        raise ValueError(f"max_probes must be >= 1, got {max_probes}.")

    t0 = time.perf_counter()
    active_indexer = indexer_instance if indexer_instance is not None else indexer
    total_items = active_indexer.get_count(datasource=datasource)

    empty_stages = {
        "recall": {"probes_evaluated": 0, "candidates_recalled": 0, "elapsed_ms": 0.0},
        "io_load": {"images_loaded": 0, "elapsed_ms": 0.0},
        "verify": {
            "verifier": "DiffMaskVerifier",
            "pairs_verified": 0,
            "batches_formed": 0,
            "elapsed_ms": 0.0,
        },
    }

    if total_items < 2:
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
        return _build_discover_response(
            batches=[],
            probes=0,
            elapsed_ms=elapsed_ms,
            datasource=datasource,
            max_diff_ratio=resolved_diff,
            max_hamming=resolved_hamming,
            mode=mode,
            stages=empty_stages,
        )

    # Initialize unvisited pool
    unvisited: set[int] = set(range(total_items))
    candidate_seeds: list[int] = list(unvisited)

    if seed_strategy == "random":
        rng = random.Random(random_seed)
        rng.shuffle(candidate_seeds)

    verifier = DiffMaskVerifier(threshold=resolved_diff)
    batches: list[dict[str, Any]] = []
    probes = 0

    # Telemetry accumulators
    t_recall_total = 0.0
    t_io_total = 0.0
    t_verify_total = 0.0
    total_candidates_recalled = 0
    total_images_loaded = 0
    total_pairs_verified = 0

    # Per-call bounded prepared texture buffer cache (eliminates redundant RGBA->uint8 work)
    prep_cache: OrderedDict[str, PreparedDiffTexture] = OrderedDict()
    target_candidates = batch_size - 1

    for seed_idx in candidate_seeds:
        if seed_idx not in unvisited:
            continue

        # Check quota before incrementing probe counter (P2 bugfix)
        if probes >= max_probes or len(batches) >= max_batches:
            break

        probes += 1

        seed_meta = active_indexer.get_metadata(seed_idx, datasource=datasource)
        if not seed_meta:
            unvisited.discard(seed_idx)
            continue

        seed_phash = seed_meta.get("phash", "")
        if not seed_phash:
            unvisited.discard(seed_idx)
            continue

        # Adaptive recall + verification loop: expand k until verified matches fill batch,
        # or all items are searched, or monotonic Hamming distance exceeds max_hamming.
        curr_k = min(
            total_items,
            max(batch_size * settings.discover_recall_multiplier, settings.discover_min_recall_k),
        )
        seed_path = seed_meta.get("path", "")
        evaluated_cands: set[int] = set()
        matching_members: list[dict[str, Any]] = []
        seed_img_missing = False
        seed_prep: PreparedDiffTexture | None = None

        while True:
            t_rec_0 = time.perf_counter()
            dists, ids = active_indexer.search_binary(seed_phash, k=curr_k, datasource=datasource)
            t_recall_total += time.perf_counter() - t_rec_0

            new_candidate_ids: list[int] = []
            candidate_dists: dict[int, int] = {}
            max_recalled_dist = 0

            for d, idx in zip(dists, ids):
                if idx < 0:
                    continue
                d_val = int(d)
                max_recalled_dist = max(max_recalled_dist, d_val)
                if idx == seed_idx or idx not in unvisited or idx in evaluated_cands:
                    continue
                if d_val <= resolved_hamming:
                    new_candidate_ids.append(idx)
                    candidate_dists[idx] = d_val

            total_candidates_recalled += len(new_candidate_ids)

            if new_candidate_ids:
                chunk_size = max(8, target_candidates * 4)
                for chunk_start in range(0, len(new_candidate_ids), chunk_size):
                    if len(matching_members) >= target_candidates:
                        break
                    chunk_ids = new_candidate_ids[chunk_start : chunk_start + chunk_size]
                    chunk_metas: dict[int, dict] = {}
                    local_preps: dict[str, PreparedDiffTexture] = {}
                    paths_to_load: list[str] = []

                    if seed_prep is None:
                        seed_prep = _cache_get(prep_cache, seed_path) if seed_path else None
                        if seed_prep is None and seed_path and Path(seed_path).exists():
                            paths_to_load.append(seed_path)

                    for cand_idx in chunk_ids:
                        c_meta = active_indexer.get_metadata(cand_idx, datasource=datasource)
                        if c_meta:
                            chunk_metas[cand_idx] = c_meta
                            c_path = c_meta.get("path", "")
                            if not c_path:
                                continue
                            cached = _cache_get(prep_cache, c_path)
                            if cached is not None:
                                local_preps[c_path] = cached
                            elif Path(c_path).exists():
                                paths_to_load.append(c_path)

                    if paths_to_load:
                        paths_to_load = list(dict.fromkeys(paths_to_load))
                        t_io_0 = time.perf_counter()
                        loaded_imgs, ok_paths, _ = load_images(paths_to_load)
                        total_images_loaded += len(ok_paths)
                        t_io_total += time.perf_counter() - t_io_0

                        t_prep_0 = time.perf_counter()
                        try:
                            for p, img in zip(ok_paths, loaded_imgs):
                                prep = verifier.prepare(img)
                                local_preps[p] = prep
                                _cache_put(prep_cache, p, prep)
                        finally:
                            for img in loaded_imgs:
                                img.close()
                        t_verify_total += time.perf_counter() - t_prep_0

                    if seed_prep is None:
                        seed_prep = local_preps.get(seed_path)
                    if seed_prep is None:
                        logger.warning(
                            "Seed texture %s (%s) not found on disk, skipping probe",
                            seed_idx,
                            seed_path,
                        )
                        seed_img_missing = True
                        break

                    ready_entries: list[tuple[int, dict, PreparedDiffTexture]] = []
                    for cand_idx in chunk_ids:
                        evaluated_cands.add(cand_idx)
                        cand_meta = chunk_metas.get(cand_idx)
                        if not cand_meta:
                            continue

                        cand_path = cand_meta.get("path", "")
                        cand_prep = local_preps.get(cand_path) or _cache_get(prep_cache, cand_path)
                        if cand_prep is None:
                            logger.warning(
                                "Candidate %s (%s) not found on disk, skipping",
                                cand_idx,
                                cand_path,
                            )
                            continue
                        ready_entries.append((cand_idx, cand_meta, cand_prep))

                    if not ready_entries:
                        continue

                    t_ver_0 = time.perf_counter()
                    verifications = verifier.verify_prepared_batch(
                        seed_prep, [entry[2] for entry in ready_entries]
                    )
                    t_verify_total += time.perf_counter() - t_ver_0

                    for (cand_idx, cand_meta, _), verification in zip(ready_entries, verifications):
                        total_pairs_verified += 1
                        cand_path = cand_meta.get("path", "")
                        cand_fname = cand_meta.get("filename", "")
                        cand_phash_dist = candidate_dists[cand_idx]
                        cand_dhash = cand_meta.get("dhash", "")
                        cand_dhash_dist = 999
                        if seed_meta.get("dhash") and cand_dhash:
                            cand_dhash_dist = hamming_distance(seed_meta["dhash"], cand_dhash)

                        # Match criteria strictly enforce unrounded verifier.passed (NO bypass)
                        is_match = verification.passed
                        if not is_match:
                            match_level = "none"
                        elif mode == "variants":
                            match_level = "suspected"
                        elif mode == "confirmed":
                            match_level = "confirmed"
                        else:
                            match_level = (
                                "confirmed"
                                if verification.diff_ratio <= settings.diffmask_diff_ratio_threshold
                                else "suspected"
                            )

                        if is_match:
                            matching_members.append(
                                {
                                    "id": cand_idx,
                                    "filename": cand_fname,
                                    "datasource": datasource,
                                    "dhash_distance": cand_dhash_dist,
                                    "phash_distance": cand_phash_dist,
                                    "verifier_score": round(float(verification.score), 4),
                                    "diff_ratio": round(float(verification.diff_ratio), 4),
                                    "match_level": match_level,
                                    "path": cand_path,
                                }
                            )
                            if len(matching_members) >= target_candidates:
                                break

            # Stop only when verified matches fill batch, or search exhausted,
            # or monotonic Hamming distance strictly exceeds threshold.
            if (
                seed_img_missing
                or len(matching_members) >= target_candidates
                or curr_k >= total_items
                or max_recalled_dist > resolved_hamming
            ):
                break

            # Exponentially expand recall window to bypass eliminated or rejected items
            curr_k = min(total_items, max(curr_k * 2, curr_k + 16))

        if seed_img_missing:
            unvisited.discard(seed_idx)
            continue

        # If we successfully formed a cluster (seed + >= 1 verified peer)
        if matching_members:
            matching_members.sort(key=lambda m: (-m["verifier_score"], m["phash_distance"]))

            seed_match_level = "suspected" if mode == "variants" else "confirmed"
            seed_item = {
                "id": seed_idx,
                "filename": seed_meta.get("filename", ""),
                "datasource": datasource,
                "dhash_distance": 0,
                "phash_distance": 0,
                "verifier_score": 1.0,
                "diff_ratio": 0.0,
                "match_level": seed_match_level,
                "path": seed_path,
            }

            max_diff = max(m["diff_ratio"] for m in matching_members)
            batch = {
                "batch_id": len(batches) + 1,
                "size": len(matching_members) + 1,
                "mode": mode,
                "datasource": datasource,
                "seed": seed_item,
                "members": matching_members,
                "max_diff_ratio": round(max_diff, 4),
            }
            batches.append(batch)

            # Dynamic Elimination: remove all cluster members from unvisited pool
            unvisited.discard(seed_idx)
            for m in matching_members:
                unvisited.discard(m["id"])

            # Immediate exit when target max_batches reached to prevent probe inflation
            if len(batches) >= max_batches:
                break
        else:
            unvisited.discard(seed_idx)

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
    stages = {
        "recall": {
            "probes_evaluated": probes,
            "candidates_recalled": total_candidates_recalled,
            "elapsed_ms": round(t_recall_total * 1000, 3),
        },
        "io_load": {
            "images_loaded": total_images_loaded,
            "elapsed_ms": round(t_io_total * 1000, 3),
        },
        "verify": {
            "verifier": "DiffMaskVerifier",
            "pairs_verified": total_pairs_verified,
            "batches_formed": len(batches),
            "elapsed_ms": round(t_verify_total * 1000, 3),
        },
    }

    logger.info(
        "Discovered %d batches in %.2fms (diff<=%.2f, hamming<=%d, probes=%d, remaining=%d)",
        len(batches),
        elapsed_ms,
        resolved_diff,
        resolved_hamming,
        probes,
        len(unvisited),
    )

    return _build_discover_response(
        batches=batches,
        probes=probes,
        elapsed_ms=elapsed_ms,
        datasource=datasource,
        max_diff_ratio=resolved_diff,
        max_hamming=resolved_hamming,
        mode=mode,
        stages=stages,
    )
