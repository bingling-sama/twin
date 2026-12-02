import { DiscoverResponse, DiscoverParams } from "../../shared/api/twin";

/**
   * Sanitizes a CSV cell value against formula injection and CSV syntax breaks.
   */
export function sanitizeCsvCell(value: unknown): string {
  if (value === null || value === undefined) {
    return "";
  }
  let str = String(value);
  // Formula-injection protection: if string starts with formula triggers
  if (typeof value === "string" && /^[=+\-@\t\r]/.test(str)) {
    str = "'" + str;
  }
  // If string contains comma, quote, newline or carriage return, wrap in quotes and escape internal quotes
  if (/[",\n\r]/.test(str)) {
    str = '"' + str.replace(/"/g, '""') + '"';
  }
  return str;
}

/**
   * Builds a pretty-printed JSON export string for a discovery run.
   */
export function buildDiscoverJsonExport(
  result: DiscoverResponse,
  params: DiscoverParams,
  meta: { exportedAt: string; clientElapsedMs: number | null }
): string {
  const exportPayload = {
    snapshot_scope: "Current budget-bounded discovery run only; not a full-index list.",
    exported_at: meta.exportedAt,
    client_elapsed_ms: meta.clientElapsedMs,
    params,
    result,
  };
  return JSON.stringify(exportPayload, null, 2);
}

/**
   * Builds a CSV export string for discovery batch members.
   */
export function buildDiscoverCsvExport(
  result: DiscoverResponse,
  params: DiscoverParams,
  meta: { exportedAt: string }
): string {
  const headers = [
    "batch_id",
    "batch_size",
    "datasource",
    "max_diff_ratio_threshold",
    "max_hamming_threshold",
    "seed_strategy",
    "seed_id",
    "seed_filename",
    "member_id",
    "member_filename",
    "match_level",
    "phash_distance",
    "dhash_distance",
    "diff_ratio",
    "verifier_score",
    "batch_max_diff_ratio",
    "exported_at",
  ];

  const rows: string[] = [headers.join(",")];

  for (const batch of result.batches) {
    for (const member of batch.members) {
      const rowData = [
        batch.batch_id,
        batch.size,
        batch.datasource,
        result.max_diff_ratio ?? params.max_diff_ratio,
        result.max_hamming ?? params.max_hamming,
        params.seed_strategy,
        batch.seed.id,
        batch.seed.filename,
        member.id,
        member.filename,
        member.match_level,
        member.phash_distance,
        member.dhash_distance,
        member.diff_ratio,
        member.verifier_score,
        batch.max_diff_ratio,
        meta.exportedAt,
      ];
      rows.push(rowData.map(sanitizeCsvCell).join(","));
    }
  }

  return rows.join("\r\n");
}

/**
   * Triggers a browser download of text content using a Blob and temporary anchor element.
   */
export function triggerDownload(filename: string, content: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
