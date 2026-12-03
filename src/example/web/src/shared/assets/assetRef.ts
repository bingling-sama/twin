import { imageUrl, type DatasourceType } from "../api/twin";

export type AssetDatasource = DatasourceType;

export interface AssetPairMetrics {
  source: "discover";
  seedId?: number;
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
 * Generates a unique identity key for an asset across datasources.
 */
export function assetKey(ref: Pick<AssetRef, "datasource" | "filename" | "id">): string {
  return `${ref.datasource}:${ref.filename}:${ref.id ?? "na"}`;
}

/**
 * Resolves the safe, datasource-qualified backend image URL for an AssetRef.
 */
export function assetImageUrl(ref: Pick<AssetRef, "filename" | "datasource" | "id">): string {
  return imageUrl(ref.filename, { datasource: ref.datasource, id: ref.id });
}

/**
 * Compares two AssetRefs by datasource, filename, and id (when both defined).
 */
export function isSameAsset(a: AssetRef | null, b: AssetRef | null): boolean {
  if (!a || !b) return false;
  if (a.datasource !== b.datasource || a.filename !== b.filename) return false;
  if (a.id !== undefined && b.id !== undefined && a.id !== b.id) return false;
  return true;
}
