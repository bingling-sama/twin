import type {
  DatasourceType,
  DiscoverParams,
  DiscoveryMode,
  SeedStrategy,
} from "../../shared/api/twin";

export const DISCOVER_BOUNDS = {
  max_batches: { min: 1, max: 50 },
  batch_size: { min: 2, max: 20 },
  max_probes: { min: 1, max: 1000 },
} as const;

export interface DiscoverFormValues {
  datasource: DatasourceType;
  mode: DiscoveryMode;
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

export function parseDiscoverSearchParams(
  searchParams: URLSearchParams,
  fallback: DiscoverParams
): DiscoverParams {
  const dsParam = searchParams.get("datasource");
  const modeParam = searchParams.get("mode");
  const seedStrategyParam = searchParams.get("seed_strategy");

  return {
    datasource: dsParam === "cape" ? "cape" : dsParam === "skin" ? "skin" : fallback.datasource,
    mode: modeParam === "variants" ? "variants" : modeParam === "confirmed" ? "confirmed" : fallback.mode,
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
  const mb = Number.parseInt(form.maxBatchesStr, 10);
  const bs = Number.parseInt(form.batchSizeStr, 10);
  const mp = Number.parseInt(form.maxProbesStr, 10);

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
      mode: form.mode,
      max_batches: mb,
      batch_size: bs,
      max_probes: mp,
      seed_strategy: form.seedStrategy,
    },
  };
}
