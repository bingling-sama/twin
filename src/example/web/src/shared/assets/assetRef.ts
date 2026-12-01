export type AssetDatasource = "skin" | "cape";

export interface AssetPairMetrics {
  source: "discover";
  seedFilename: string;
  dhashDistance?: number;
  phashDistance?: number;
  diffRatio?: number;
  verifierScore?: number;
  matchLevel?: "confirmed" | "suspected" | "none";
}

export interface AssetRef {
  id?: number;
  filename: string;
  datasource: AssetDatasource;
  path?: string;
  dhashHex?: string;
  phashHex?: string;
  metrics?: AssetPairMetrics;
}

/**
 * Returns a unique key string for an asset reference.
 */
export function assetKey(ref: Pick<AssetRef, "datasource" | "filename" | "id">): string {
  return `${ref.datasource}:${ref.filename}:${ref.id ?? "na"}`;
}

/**
 * Returns the API image URL for an asset reference.
 */
export function assetImageUrl(ref: Pick<AssetRef, "filename" | "datasource" | "id">): string {
  return `/api/v1/images/${encodeURIComponent(ref.filename)}?datasource=${encodeURIComponent(ref.datasource)}${
    ref.id !== undefined ? `&id=${ref.id}` : ""
  }`;
}

/**
 * Compares two asset references for equality by datasource, filename, and id (when both defined).
 */
export function isSameAsset(a: AssetRef | null, b: AssetRef | null): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  if (a.datasource !== b.datasource || a.filename !== b.filename) {
    return false;
  }
  if (a.id !== undefined && b.id !== undefined) {
    return a.id === b.id;
  }
  return true;
}
