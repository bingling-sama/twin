import { StrictMode } from "react";
import { describe, it, expect, beforeAll, afterEach, afterAll, vi } from "vitest";
import { render, screen, waitFor, fireEvent } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { setupServer } from "msw/node";
import { http, HttpResponse } from "msw";

import { SessionProvider } from "../../../app/session-store";
import { useSession } from "../../../app/session-context";
import { AppRoutes } from "../../../app/router";
import type { DiscoverResponse, SearchResponse } from "../../../shared/api/twin";

const sampleDiscoverResponse: DiscoverResponse = {
  count: 1,
  total_probes: 10,
  query_time_ms: 45,
  datasource: "cape",
  mode: null,
  max_diff_ratio: 0.35,
  max_hamming: 12,
  batches: [
    {
      batch_id: 1,
      size: 2,
      datasource: "cape",
      mode: null,
      max_diff_ratio: 0.12,
      seed: {
        id: 101,
        filename: "cape_seed_01.png",
        datasource: "cape",
        dhash_distance: 0,
        phash_distance: 0,
        verifier_score: 1,
        diff_ratio: 0,
        match_level: "suspected",
        path: "/capes/seed-101.png",
      },
      members: [
        {
          id: 202,
          filename: "cape_variant_02.png",
          datasource: "cape",
          path: "/capes/mem-202.png",
          match_level: "confirmed",
          phash_distance: 2,
          dhash_distance: 3,
          diff_ratio: 0.05,
          verifier_score: 0.98,
        },
      ],
    },
  ],
  stages: {
    recall: { probes_evaluated: 10, candidates_recalled: 2, elapsed_ms: 15 },
    io_load: { images_loaded: 3, elapsed_ms: 10 },
    verify: { verifier: "DiffMaskVerifier", pairs_verified: 2, batches_formed: 1, elapsed_ms: 20 },
  },
};

const twoBatchResponse: DiscoverResponse = {
  ...sampleDiscoverResponse,
  count: 2,
  batches: [
    sampleDiscoverResponse.batches[0],
    {
      batch_id: 2,
      size: 2,
      datasource: "cape",
      mode: null,
      max_diff_ratio: 0.02,
      seed: {
        id: 301,
        filename: "other_seed_03.png",
        datasource: "cape",
        dhash_distance: 0,
        phash_distance: 0,
        verifier_score: 1,
        diff_ratio: 0,
        match_level: "suspected",
        path: "/capes/seed-301.png",
      },
      members: [
        {
          id: 302,
          filename: "other_member_04.png",
          datasource: "cape",
          path: "/capes/mem-302.png",
          match_level: "confirmed",
          phash_distance: 1,
          dhash_distance: 1,
          diff_ratio: 0.02,
          verifier_score: 0.99,
        },
      ],
    },
  ],
};

const sampleSearchResponse: SearchResponse = {
  results: [
    {
      id: 101,
      filename: "searched_texture.png",
      distance: 0,
      match_level: "confirmed",
      stages_passed: 3,
      dhash_distance: 0,
      phash_distance: 0,
      verifier_score: 0.99,
      verifier_type: "diffmask",
      datasource: "cape",
      ssim_score: 0.99,
      dhash_hex: "0",
      phash_hex: "0",
      path: "/capes/searched.png",
    },
  ],
  count: 1,
  datasource: "cape",
  query_time_ms: 12,
  stages: {
    classifier: { texture_type: "cape", datasource: "cape", elapsed_ms: 1 },
    simd_recall: { in: 1, out: 1, elapsed_ms: 2 },
    verify: { in: 1, out: 1, elapsed_ms: 9 },
  },
};

const server = setupServer(
  http.get("*/api/v1/discover/batches", ({ request }) => {
    const url = new URL(request.url);
    const maxDiffRatio = Number(url.searchParams.get("max_diff_ratio") ?? "0.05");
    const maxHamming = Number(url.searchParams.get("max_hamming") ?? "4");
    const ds = (url.searchParams.get("datasource") as "skin" | "cape") || "cape";
    return HttpResponse.json({
      ...sampleDiscoverResponse,
      mode: null,
      max_diff_ratio: maxDiffRatio,
      max_hamming: maxHamming,
      datasource: ds,
    });
  }),
  http.get("*/api/v1/health", () => HttpResponse.json({ status: "ok", indexed_count: 10 })),
  http.get("*/api/v1/sync/status", () => HttpResponse.json({ running: false })),
  http.get("*/api/v1/config", () => HttpResponse.json({})),
  http.post("*/api/v1/search", () => HttpResponse.json(sampleSearchResponse)),
  http.get("*/api/v1/images/:filename", () =>
    new HttpResponse(new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]), {
      headers: { "Content-Type": "image/png" },
    })
  )
);

beforeAll(() => {
  server.listen();
});

afterEach(() => {
  server.resetHandlers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

afterAll(() => {
  server.close();
});

function renderApp(route: string = "/discover") {
  return render(
    <MemoryRouter initialEntries={[route]}>
      <SessionProvider>
        <AppRoutes />
      </SessionProvider>
    </MemoryRouter>
  );
}

describe("DiscoverPage & Closed-Loop Integration Tests", () => {
  it("a) never auto-runs on mount, URL restore, or window focus", () => {
    let requestCount = 0;
    server.use(
      http.get("*/api/v1/discover/batches", () => {
        requestCount++;
        return HttpResponse.json(sampleDiscoverResponse);
      })
    );

    renderApp("/discover?datasource=cape&max_diff_ratio=0.15&max_hamming=8&max_probes=1");

    expect(screen.getByRole("button", { name: /Cape \(披风\)/i })).toBeInTheDocument();
    expect(screen.getByLabelText(/最大差异比/i)).toHaveValue(0.15);
    expect(screen.getByLabelText(/pHash 召回半径/i)).toHaveValue(8);
    expect(requestCount).toBe(0);

    // Preset fills threshold inputs cleanly without auto-running
    fireEvent.click(screen.getByRole("button", { name: /宽松变体 \(35% \/ H≤12\)/i }));
    expect(screen.getByLabelText(/最大差异比/i)).toHaveValue(0.35);
    expect(screen.getByLabelText(/pHash 召回半径/i)).toHaveValue(12);
    expect(requestCount).toBe(0);

    window.dispatchEvent(new Event("focus"));
    window.dispatchEvent(new Event("online"));
    expect(requestCount).toBe(0);
  });

  it("b) enforces bounds validation (including thresholds) and supports max_probes=1", async () => {
    let seenUrl = "";
    let requestCount = 0;
    server.use(
      http.get("*/api/v1/discover/batches", ({ request }) => {
        requestCount++;
        seenUrl = request.url;
        return HttpResponse.json(sampleDiscoverResponse);
      })
    );

    renderApp("/discover?datasource=cape&mode=variants");

    // Legacy ?mode=variants falls back to 0.35 / 12 cleanly
    const diffInput = screen.getByLabelText(/最大差异比/i);
    const hammingInput = screen.getByLabelText(/pHash 召回半径/i);
    expect(diffInput).toHaveValue(0.35);
    expect(hammingInput).toHaveValue(12);

    const submitBtn = screen.getByRole("button", { name: /开始发现/i });

    fireEvent.change(diffInput, { target: { value: "1.2" } });
    fireEvent.click(submitBtn);
    expect(screen.getByText(/max_diff_ratio 必须在 0 到 1 之间/i)).toBeInTheDocument();
    expect(requestCount).toBe(0);

    fireEvent.change(diffInput, { target: { value: "0.2" } });
    fireEvent.change(hammingInput, { target: { value: "65" } });
    fireEvent.click(submitBtn);
    expect(screen.getByText(/max_hamming 必须在 0 到 64 之间/i)).toBeInTheDocument();
    expect(requestCount).toBe(0);

    fireEvent.change(hammingInput, { target: { value: "8" } });
    fireEvent.click(screen.getByRole("button", { name: /高级参数/i }));
    const maxProbesInput = screen.getByLabelText(/最大探测次数/i);
    fireEvent.change(maxProbesInput, { target: { value: "0" } });

    fireEvent.click(submitBtn);

    expect(screen.getByText(/max_probes 必须在 1 到 1000 之间/i)).toBeInTheDocument();
    expect(requestCount).toBe(0);

    fireEvent.change(maxProbesInput, { target: { value: "1" } });
    fireEvent.click(submitBtn);

    await waitFor(() => {
      expect(requestCount).toBe(1);
    });
    expect(seenUrl).toContain("datasource=cape");
    expect(seenUrl).toContain("max_diff_ratio=0.2");
    expect(seenUrl).toContain("max_hamming=8");
    expect(seenUrl).toContain("max_probes=1");
    expect(seenUrl).not.toContain("mode=");

    expect(await screen.findByText(/成员仅与代表图验证相似/i)).toBeInTheDocument();
    expect(screen.getByText(/非全库查重完成/i)).toBeInTheDocument();
    expect(screen.getByText(/DiffMaskVerifier/i)).toBeInTheDocument();
  });

  it("c) handles zero batches and error recovery while preserving previous result", async () => {
    let mode: "ok" | "fail" | "empty" = "ok";
    server.use(
      http.get("*/api/v1/discover/batches", () => {
        if (mode === "fail") {
          return HttpResponse.json({ detail: "Backend error" }, { status: 500 });
        }
        if (mode === "empty") {
          return HttpResponse.json({ ...sampleDiscoverResponse, count: 0, batches: [] });
        }
        return HttpResponse.json(sampleDiscoverResponse);
      })
    );

    renderApp("/discover?datasource=cape&mode=variants");
    fireEvent.click(screen.getByRole("button", { name: /开始发现/i }));
    expect(await screen.findByText(/cape_seed_01\.png/i)).toBeInTheDocument();

    mode = "fail";
    fireEvent.click(screen.getByRole("button", { name: /重新发现/i }));
    expect(await screen.findByText(/探测失败/i)).toBeInTheDocument();
    // Previous result remains visible
    expect(screen.getByText(/cape_seed_01\.png/i)).toBeInTheDocument();

    mode = "empty";
    fireEvent.click(screen.getByRole("button", { name: /^重试$/i }));
    expect(await screen.findByText(/本次探测未发现满足条件的分组/i)).toBeInTheDocument();
  });

  it("d) drops stale responses when a newer request resolves first", async () => {
    let resolveFirst: () => void = () => {};
    const firstPromise = new Promise<void>((resolve) => {
      resolveFirst = resolve;
    });

    let callIndex = 0;
    server.use(
      http.get("*/api/v1/discover/batches", async () => {
        callIndex++;
        if (callIndex === 1) {
          await firstPromise;
          return HttpResponse.json({
            ...sampleDiscoverResponse,
            batches: [{ ...sampleDiscoverResponse.batches[0], batch_id: 999 }],
          });
        }
        return HttpResponse.json({
          ...sampleDiscoverResponse,
          batches: [{ ...sampleDiscoverResponse.batches[0], batch_id: 777 }],
        });
      })
    );

    function RaceHarness() {
      const { runDiscover } = useSession();
      return (
        <button type="button" onClick={() => void runDiscover()}>
          TriggerRun
        </button>
      );
    }

    render(
      <MemoryRouter initialEntries={["/discover"]}>
        <SessionProvider>
          <RaceHarness />
          <AppRoutes />
        </SessionProvider>
      </MemoryRouter>
    );

    // Submit button prevents accidental double-click while loading,
    // while SessionProvider's requestIdRef guards against overlapping programmatic runs:
    const triggerBtn = screen.getByRole("button", { name: "TriggerRun" });
    fireEvent.click(triggerBtn);
    await waitFor(() => {
      expect(callIndex).toBe(1);
    });
    fireEvent.click(triggerBtn);

    expect(await screen.findByText(/#777/i)).toBeInTheDocument();

    resolveFirst();
    await new Promise((r) => setTimeout(r, 20));

    expect(screen.queryByText(/#999/i)).not.toBeInTheDocument();
    expect(screen.getByText(/#777/i)).toBeInTheDocument();
  });

  it("e) shows snapshot banner on param change and exports without network calls", async () => {
    let networkRequests = 0;
    server.use(
      http.get("*/api/v1/discover/batches", () => {
        networkRequests++;
        return HttpResponse.json(sampleDiscoverResponse);
      })
    );

    // Spy on URL.createObjectURL / revokeObjectURL without replacing the URL constructor
    const createObjectURLMock = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:mock-url");
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
    const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});

    renderApp("/discover");
    fireEvent.click(screen.getByRole("button", { name: /开始发现/i }));
    expect(await screen.findByText(/cape_seed_01\.png/i)).toBeInTheDocument();

    const initialReqCount = networkRequests;

    // Change max_diff_ratio threshold preset from default 0.05/4 -> 0.35/12
    fireEvent.click(screen.getByRole("button", { name: /宽松变体 \(35% \/ H≤12\)/i }));
    expect(screen.getByText(/上次运行结果/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /导出 JSON/i }));
    fireEvent.click(screen.getByRole("button", { name: /导出 CSV/i }));

    expect(networkRequests).toBe(initialReqCount);
    expect(createObjectURLMock).toHaveBeenCalledTimes(2);
    expect(clickSpy).toHaveBeenCalledTimes(2);
  });

  it("f) shows server metrics only for verified batch pairs and warns on unrelated pairs", async () => {
    server.use(
      http.get("*/api/v1/discover/batches", () => HttpResponse.json(twoBatchResponse))
    );

    renderApp("/discover");
    fireEvent.click(screen.getByRole("button", { name: /开始发现/i }));
    expect(await screen.findByText(/cape_seed_01\.png/i)).toBeInTheDocument();

    // Compare verified batch 1 pair
    const compareButtons = screen.getAllByRole("button", { name: /对比首对/i });
    fireEvent.click(compareButtons[0]);
    expect(screen.getByText(/Server DiffMaskVerifier \(Discover batch\)/i)).toBeInTheDocument();
    expect(screen.getByText(/5\.00%/i)).toBeInTheDocument();

    fireEvent.click(screen.getAllByRole("button", { name: /Close Comparison/i })[0]);

    // Now set batch 2's seed (unrelated to batch 1's member) as Reference via Preview modal
    const previewSeedButtons = screen.getAllByRole("button", { name: /^预览$/i });
    fireEvent.click(previewSeedButtons[1]);
    fireEvent.click(screen.getByRole("button", { name: /Set as Reference/i }));
    fireEvent.click(screen.getByRole("button", { name: /^Close$/i }));

    // Open CompareDrawer from header pill
    const comparePill = screen.getAllByRole("button", { name: /对比 \(2\/2\)/i })[0];
    fireEvent.click(comparePill);

    expect(screen.getByText(/未计算成对指标/i)).toBeInTheDocument();
  });

  it("g) completes Continue Search Loop (/discover -> /search -> /discover) preserving Discover results", async () => {
    let fetchedImageUrl = "";
    let searchPosted = false;

    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:preview-url");
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});

    server.use(
      http.get("*/api/v1/discover/batches", () => HttpResponse.json(sampleDiscoverResponse)),
      http.get("*/api/v1/images/:filename", async ({ request }) => {
        fetchedImageUrl = request.url;
        // Simulate real async HTTP delay so React flushes pendingAutoSearchAsset=null before fetch resolves
        await new Promise((r) => setTimeout(r, 15));
        return new HttpResponse(new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]), {
          headers: { "Content-Type": "image/png" },
        });
      }),
      http.post("*/api/v1/search", () => {
        searchPosted = true;
        return HttpResponse.json(sampleSearchResponse);
      })
    );

    render(
      <StrictMode>
        <MemoryRouter initialEntries={["/discover?datasource=cape"]}>
          <SessionProvider>
            <AppRoutes />
          </SessionProvider>
        </MemoryRouter>
      </StrictMode>
    );
    fireEvent.click(screen.getByRole("button", { name: /开始发现/i }));
    expect(await screen.findByText(/cape_seed_01\.png/i)).toBeInTheDocument();

    const searchButtons = screen.getAllByRole("button", { name: /以此图搜索/i });
    fireEvent.click(searchButtons[0]);

    await waitFor(() => {
      expect(searchPosted).toBe(true);
    });
    expect(fetchedImageUrl).toContain("datasource=cape");
    expect(fetchedImageUrl).toContain("id=202");
    expect(await screen.findByText(/searched_texture\.png/i)).toBeInTheDocument();

    // Navigate back to Discover and verify prior results remain preserved
    fireEvent.click(screen.getByRole("link", { name: /^发现$/i }));
    expect(await screen.findByText(/cape_seed_01\.png/i)).toBeInTheDocument();
  });

  it("h) preserves 4-decimal API precision, shows asset count, and detects '0' input change in snapshot banner", async () => {
    const preciseResponse: DiscoverResponse = {
      ...sampleDiscoverResponse,
      batches: [
        {
          ...sampleDiscoverResponse.batches[0],
          max_diff_ratio: 0.1234,
          members: [
            {
              ...sampleDiscoverResponse.batches[0].members[0],
              diff_ratio: 0.1234,
              verifier_score: 0.8766,
            },
          ],
        },
      ],
    };

    server.use(
      http.get("*/api/v1/discover/batches", () => HttpResponse.json(preciseResponse))
    );

    renderApp("/discover");
    fireEvent.click(screen.getByRole("button", { name: /开始发现/i }));

    expect(await screen.findByText(/2 个返回素材/i)).toBeInTheDocument();
    expect(screen.getAllByText(/0\.1234/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/0\.8766/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /高级参数/i }));
    fireEvent.change(screen.getByLabelText(/最大探测次数/i), { target: { value: "0" } });
    expect(screen.getByText(/上次运行结果/i)).toBeInTheDocument();
  });

  it("i) manages AssetPreviewModal Escape closing and focus restoration only when open", async () => {
    server.use(
      http.get("*/api/v1/discover/batches", () => HttpResponse.json(sampleDiscoverResponse))
    );

    renderApp("/discover");
    fireEvent.click(screen.getByRole("button", { name: /开始发现/i }));
    expect(await screen.findByText(/cape_seed_01\.png/i)).toBeInTheDocument();

    // Closed modal should not steal focus on Escape or render dialog
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();

    const previewBtn = screen.getByRole("button", { name: /^预览成员$/i });
    previewBtn.focus();
    expect(document.activeElement).toBe(previewBtn);

    fireEvent.click(previewBtn);
    const dialog = screen.getByRole("dialog");
    expect(dialog).toBeInTheDocument();
    expect(dialog.contains(document.activeElement)).toBe(true);

    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(document.activeElement).toBe(previewBtn);
  });

  it("j) rejects pairwise metrics when same-named seed has a different seedId", async () => {
    const sameNameDifferentIdResponse: DiscoverResponse = {
      ...twoBatchResponse,
      batches: [
        twoBatchResponse.batches[0],
        {
          ...twoBatchResponse.batches[1],
          seed: {
            ...twoBatchResponse.batches[1].seed,
            id: 999,
            filename: "cape_seed_01.png", // Same filename as batch 1 seed, different ID!
          },
        },
      ],
    };

    server.use(
      http.get("*/api/v1/discover/batches", () => HttpResponse.json(sameNameDifferentIdResponse))
    );

    renderApp("/discover");
    fireEvent.click(screen.getByRole("button", { name: /开始发现/i }));
    expect((await screen.findAllByText(/cape_variant_02\.png/i)).length).toBeGreaterThanOrEqual(1);

    // Put batch 1's member as Candidate
    fireEvent.click(screen.getAllByRole("button", { name: /对比首对/i })[0]);
    expect(screen.getByText(/Server DiffMaskVerifier \(Discover batch\)/i)).toBeInTheDocument();
    fireEvent.click(screen.getAllByRole("button", { name: /Close Comparison/i })[0]);

    // Replace Reference with batch 2's same-named seed (id=999 vs expected seedId=101)
    const previewSeedBtns = screen.getAllByRole("button", { name: /^预览$/i });
    fireEvent.click(previewSeedBtns[1]);
    fireEvent.click(screen.getByRole("button", { name: /Set as Reference/i }));
    fireEvent.click(screen.getByRole("button", { name: /^Close$/i }));

    fireEvent.click(screen.getAllByRole("button", { name: /对比 \(2\/2\)/i })[0]);
    expect(screen.getByText(/未计算成对指标/i)).toBeInTheDocument();
  });

  it("k) rejects non-numeric int suffixes, falls back on empty max_diff_ratio, and preserves export params on error", async () => {
    const createObjectURLMock = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:mock-url");
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});

    let failSecond = false;
    server.use(
      http.get("*/api/v1/discover/batches", () => {
        if (failSecond) {
          return HttpResponse.json({ detail: "Boom" }, { status: 500 });
        }
        return HttpResponse.json({ ...sampleDiscoverResponse, datasource: "cape" });
      })
    );

    // Empty ?max_diff_ratio= must fall back to 0.05 instead of coercing "" -> 0
    renderApp("/discover?datasource=cape&max_diff_ratio=");
    expect(screen.getByLabelText(/最大差异比/i)).toHaveValue(0.05);

    // Reject trailing garbage like "5abc" on strict integer inputs
    fireEvent.click(screen.getByRole("button", { name: /高级参数/i }));
    const maxBatchesInput = screen.getByLabelText(/最大分组数/i);
    fireEvent.change(maxBatchesInput, { target: { value: "5abc" } });
    fireEvent.click(screen.getByRole("button", { name: /开始发现/i }));
    expect(screen.getByText(/max_batches 必须在 1 到 50 之间/i)).toBeInTheDocument();

    // Run valid discover
    fireEvent.change(maxBatchesInput, { target: { value: "5" } });
    fireEvent.click(screen.getByRole("button", { name: /开始发现/i }));
    expect(await screen.findByText(/cape_seed_01\.png/i)).toBeInTheDocument();

    // Switch to Skin + failed second run -> export should still reflect last successful Cape params
    failSecond = true;
    fireEvent.click(screen.getByRole("button", { name: /Skin \(皮肤\)/i }));
    fireEvent.click(screen.getByRole("button", { name: /重新发现/i }));
    expect(await screen.findByText(/探测失败/i)).toBeInTheDocument();

    let exportedBlobText = "";
    const origBlob = globalThis.Blob;
    vi.stubGlobal(
      "Blob",
      class extends origBlob {
        constructor(parts?: BlobPart[], opts?: BlobPropertyBag) {
          super(parts, opts);
          exportedBlobText = parts ? parts.map(String).join("") : "";
        }
      }
    );
    fireEvent.click(screen.getByRole("button", { name: /导出 JSON/i }));
    expect(createObjectURLMock).toHaveBeenCalled();
    expect(JSON.parse(exportedBlobText).params.datasource).toBe("cape");
  });
});
