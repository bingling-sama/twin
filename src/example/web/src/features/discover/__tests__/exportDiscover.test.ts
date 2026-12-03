import { describe, it, expect } from "vitest";
import {
  sanitizeCsvCell,
  buildDiscoverCsvExport,
  buildDiscoverJsonExport,
} from "../exportDiscover";
import { DiscoverResponse, DiscoverParams } from "../../../shared/api/twin";

describe("exportDiscover utils", () => {
  describe("sanitizeCsvCell", () => {
    it("handles null and undefined values by returning empty string", () => {
      expect(sanitizeCsvCell(null)).toBe("");
      expect(sanitizeCsvCell(undefined)).toBe("");
    });

    it("neutralizes formula injection triggers (=, +, -, @, \\t, \\r)", () => {
      expect(sanitizeCsvCell("=cmd|' /C calc'")).toBe("'=cmd|' /C calc'");
      expect(sanitizeCsvCell("+1+1")).toBe("'+1+1");
      expect(sanitizeCsvCell("-2-2")).toBe("'-2-2");
      expect(sanitizeCsvCell("@SUM(A1:A2)")).toBe("'@SUM(A1:A2)");
      expect(sanitizeCsvCell("\tfoo")).toBe("'\tfoo");
      expect(sanitizeCsvCell("\rbar")).toBe('"\'\rbar"');
    });

    it("escapes quotes, commas, and newlines properly according to CSV spec", () => {
      expect(sanitizeCsvCell("hello,world")).toBe('"hello,world"');
      expect(sanitizeCsvCell('say "hello"')).toBe('"say ""hello"""');
      expect(sanitizeCsvCell("line1\nline2")).toBe('"line1\nline2"');
      expect(sanitizeCsvCell("line1\rline2")).toBe('"line1\rline2"');
    });

    it("passes safe normal strings through without extra quoting", () => {
      expect(sanitizeCsvCell("skin_knight_01.png")).toBe("skin_knight_01.png");
      expect(sanitizeCsvCell(12345)).toBe("12345");
    });
  });

  describe("buildDiscoverCsvExport", () => {
    it("outputs header row and 1 row per member, escaping formula-prefixed filenames", () => {
      const mockParams: DiscoverParams = {
        datasource: "skin",
        max_diff_ratio: 0.15,
        max_hamming: 8,
        max_batches: 5,
        batch_size: 4,
        max_probes: 100,
        seed_strategy: "random",
      };

      const mockResponse: DiscoverResponse = {
        count: 1,
        total_probes: 50,
        query_time_ms: 120,
        datasource: "skin",
        mode: null,
        max_diff_ratio: 0.15,
        max_hamming: 8,
        stages: {
          recall: { probes_evaluated: 50, candidates_recalled: 2, elapsed_ms: 10 },
          io_load: { images_loaded: 2, elapsed_ms: 5 },
          verify: { verifier: "DiffMaskVerifier", pairs_verified: 1, batches_formed: 1, elapsed_ms: 105 },
        },
        batches: [
          {
            batch_id: 1,
            size: 2,
            datasource: "skin",
            mode: null,
            max_diff_ratio: 0.15,
            seed: {
              id: 101,
              filename: "=malicious_seed.png",
              datasource: "skin",
              dhash_distance: 0,
              phash_distance: 0,
              verifier_score: 1,
              diff_ratio: 0,
              match_level: "suspected",
              path: "/skins/seed-1.png",
            },
            members: [
              {
                id: 102,
                filename: "+variant_1.png",
                datasource: "skin",
                path: "/skins/mem-1.png",
                match_level: "suspected",
                phash_distance: 4,
                dhash_distance: 6,
                diff_ratio: 0.08,
                verifier_score: 0.92,
              },
            ],
          },
        ],
      };

      const exportedAt = "2026-12-01T00:00:00.000Z";
      const csv = buildDiscoverCsvExport(mockResponse, mockParams, { exportedAt });

      const lines = csv.split("\r\n");
      expect(lines.length).toBe(2); // Header + 1 member row

      // Check header
      expect(lines[0]).toContain("batch_id");
      expect(lines[0]).toContain("max_diff_ratio_threshold");
      expect(lines[0]).toContain("max_hamming_threshold");
      expect(lines[0]).toContain("seed_filename");
      expect(lines[0]).toContain("member_filename");

      // Check row values and formula neutralization for =malicious_seed.png and +variant_1.png
      expect(lines[1]).toContain("1,2,skin,0.15,8");
      expect(lines[1]).toContain("'=malicious_seed.png");
      expect(lines[1]).toContain("'+variant_1.png");
      expect(lines[1]).toContain("0.08");
      expect(lines[1]).toContain(exportedAt);
    });
  });

  describe("buildDiscoverJsonExport", () => {
    it("produces valid JSON with snapshot_scope, exported_at, params, client_elapsed_ms, and result", () => {
      const mockParams: DiscoverParams = {
        datasource: "cape",
        max_diff_ratio: 0.05,
        max_hamming: 4,
        max_batches: 2,
        batch_size: 3,
        max_probes: 50,
        seed_strategy: "sequential",
      };

      const mockResponse: DiscoverResponse = {
        count: 0,
        total_probes: 50,
        query_time_ms: 85,
        datasource: "cape",
        mode: null,
        max_diff_ratio: 0.05,
        max_hamming: 4,
        batches: [],
        stages: {
          recall: { probes_evaluated: 50, candidates_recalled: 0, elapsed_ms: 50 },
          io_load: { images_loaded: 0, elapsed_ms: 0 },
          verify: { verifier: "DiffMaskVerifier", pairs_verified: 0, batches_formed: 0, elapsed_ms: 0 },
        },
      };

      const exportedAt = "2026-12-01T01:00:00.000Z";
      const clientElapsedMs = 142.5;

      const jsonStr = buildDiscoverJsonExport(mockResponse, mockParams, {
        exportedAt,
        clientElapsedMs,
      });

      const parsed = JSON.parse(jsonStr);
      expect(parsed).toHaveProperty("snapshot_scope");
      expect(parsed.exported_at).toBe(exportedAt);
      expect(parsed.client_elapsed_ms).toBe(clientElapsedMs);
      expect(parsed.params).toEqual(mockParams);
      expect(parsed.result).toEqual(mockResponse);
    });
  });
});
