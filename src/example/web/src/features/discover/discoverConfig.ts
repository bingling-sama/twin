import type {
  DatasourceType,
  DiscoverParams,
  SeedStrategy,
} from "../../shared/api/twin";

export const DISCOVER_BOUNDS = {
  max_diff_ratio: { min: 0.0, max: 1.0, step: 0.01 },
  max_hamming: { min: 0, max: 64 },
  max_batches: { min: 1, max: 50 },
  batch_size: { min: 2, max: 20 },
  max_probes: { min: 1, max: 1000 },
} as const;

export interface DiscoverThresholdPreset {
  id: "strict" | "light" | "broad";
  label: string;
  max_diff_ratio: number;
  max_hamming: number;
}

export const DISCOVER_THRESHOLD_PRESETS: readonly DiscoverThresholdPreset[] = [
  { id: "strict", label: "严格查重 (5% / H≤4)", max_diff_ratio: 0.05, max_hamming: 4 },
  { id: "light", label: "轻度变体 (15% / H≤8)", max_diff_ratio: 0.15, max_hamming: 8 },
  { id: "broad", label: "宽松变体 (35% / H≤12)", max_diff_ratio: 0.35, max_hamming: 12 },
];

export interface DiscoverFormValues {
  datasource: DatasourceType;
  maxDiffRatioStr: string;
  maxHammingStr: string;
  maxBatchesStr: string;
  batchSizeStr: string;
  maxProbesStr: string;
  seedStrategy: SeedStrategy;
}

function clampIntParam(raw: string | null, min: number, max: number, fallback: number): number {
  if (raw === null) return fallback;
  const parsed = Number.parseInt(raw, 10);
  if (Number.isNaN(parsed)) return fallback;
  return Math.min(max, Math.max(min, parsed));
}

function clampFloatParam(raw: string | null, min: number, max: number, fallback: number): number {
  if (raw === null || raw.trim() === "") return fallback;
  const parsed = Number(raw);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.round(Math.min(max, Math.max(min, parsed)) * 10000) / 10000;
}

function parseStrictInt(raw: string): number {
  const trimmed = raw.trim();
  return /^-?\d+$/.test(trimmed) ? Number.parseInt(trimmed, 10) : Number.NaN;
}

export function parseDiscoverSearchParams(
  searchParams: URLSearchParams,
  fallback: DiscoverParams
): DiscoverParams {
  const dsParam = searchParams.get("datasource");
  const modeParam = searchParams.get("mode");
  const diffParam = searchParams.get("max_diff_ratio");
  const hammingParam = searchParams.get("max_hamming");
  const seedStrategyParam = searchParams.get("seed_strategy");

  const legacyDiff =
    modeParam === "variants" ? 0.35 : modeParam === "confirmed" ? 0.05 : fallback.max_diff_ratio;
  const legacyHamming =
    modeParam === "variants" ? 12 : modeParam === "confirmed" ? 4 : fallback.max_hamming;

  return {
    datasource: dsParam === "cape" ? "cape" : dsParam === "skin" ? "skin" : fallback.datasource,
    max_diff_ratio: clampFloatParam(
      diffParam,
      DISCOVER_BOUNDS.max_diff_ratio.min,
      DISCOVER_BOUNDS.max_diff_ratio.max,
      legacyDiff
    ),
    max_hamming: clampIntParam(
      hammingParam,
      DISCOVER_BOUNDS.max_hamming.min,
      DISCOVER_BOUNDS.max_hamming.max,
      legacyHamming
    ),
    max_batches: clampIntParam(
      searchParams.get("max_batches"),
      DISCOVER_BOUNDS.max_batches.min,
      DISCOVER_BOUNDS.max_batches.max,
      fallback.max_batches
    ),
    batch_size: clampIntParam(
      searchParams.get("batch_size"),
      DISCOVER_BOUNDS.batch_size.min,
      DISCOVER_BOUNDS.batch_size.max,
      fallback.batch_size
    ),
    max_probes: clampIntParam(
      searchParams.get("max_probes"),
      DISCOVER_BOUNDS.max_probes.min,
      DISCOVER_BOUNDS.max_probes.max,
      fallback.max_probes
    ),
    seed_strategy:
      seedStrategyParam === "sequential"
        ? "sequential"
        : seedStrategyParam === "random"
        ? "random"
        : fallback.seed_strategy,
  };
}

export function validateDiscoverForm(
  form: DiscoverFormValues
): { ok: true; params: DiscoverParams } | { ok: false; error: string } {
  const diffRaw = form.maxDiffRatioStr.trim();
  const dr = diffRaw === "" ? Number.NaN : Number(diffRaw);
  const mh = parseStrictInt(form.maxHammingStr);
  const mb = parseStrictInt(form.maxBatchesStr);
  const bs = parseStrictInt(form.batchSizeStr);
  const mp = parseStrictInt(form.maxProbesStr);

  if (
    !Number.isFinite(dr) ||
    dr < DISCOVER_BOUNDS.max_diff_ratio.min ||
    dr > DISCOVER_BOUNDS.max_diff_ratio.max
  ) {
    return {
      ok: false,
      error: `max_diff_ratio 必须在 ${DISCOVER_BOUNDS.max_diff_ratio.min} 到 ${DISCOVER_BOUNDS.max_diff_ratio.max} 之间`,
    };
  }
  if (Number.isNaN(mh) || mh < DISCOVER_BOUNDS.max_hamming.min || mh > DISCOVER_BOUNDS.max_hamming.max) {
    return {
      ok: false,
      error: `max_hamming 必须在 ${DISCOVER_BOUNDS.max_hamming.min} 到 ${DISCOVER_BOUNDS.max_hamming.max} 之间`,
    };
  }
  if (Number.isNaN(mb) || mb < DISCOVER_BOUNDS.max_batches.min || mb > DISCOVER_BOUNDS.max_batches.max) {
    return {
      ok: false,
      error: `max_batches 必须在 ${DISCOVER_BOUNDS.max_batches.min} 到 ${DISCOVER_BOUNDS.max_batches.max} 之间`,
    };
  }
  if (Number.isNaN(bs) || bs < DISCOVER_BOUNDS.batch_size.min || bs > DISCOVER_BOUNDS.batch_size.max) {
    return {
      ok: false,
      error: `batch_size 必须在 ${DISCOVER_BOUNDS.batch_size.min} 到 ${DISCOVER_BOUNDS.batch_size.max} 之间`,
    };
  }
  if (Number.isNaN(mp) || mp < DISCOVER_BOUNDS.max_probes.min || mp > DISCOVER_BOUNDS.max_probes.max) {
    return {
      ok: false,
      error: `max_probes 必须在 ${DISCOVER_BOUNDS.max_probes.min} 到 ${DISCOVER_BOUNDS.max_probes.max} 之间`,
    };
  }

  return {
    ok: true,
    params: {
      datasource: form.datasource,
      max_diff_ratio: dr,
      max_hamming: mh,
      max_batches: mb,
      batch_size: bs,
      max_probes: mp,
      seed_strategy: form.seedStrategy,
    },
  };
}
