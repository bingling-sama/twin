import { describe, it, expect, beforeAll, afterEach, afterAll } from "vitest";
import { render, screen, waitFor, fireEvent } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { setupServer } from "msw/node";
import { http, HttpResponse } from "msw";

import { SessionProvider } from "../../app/session-store";
import { AppRoutes } from "../../app/router";

const server = setupServer(
  http.get("*/api/v1/health", () =>
    HttpResponse.json({
      status: "ok",
      indexed_count: 2,
      model_loaded: false,
      index_type: "IndexBinaryFlat",
      device: "",
      model_name: "",
      gpu_name: "",
      faiss_gpu_enabled: false,
      faiss_index_type: "flat",
      text_search_enabled: false,
      backfill_running: false,
      pending_embeddings: 0,
      batch_size: 64,
      auto_upgrade_enabled: true,
      auto_save_interval_s: 120,
    })
  ),
  http.get("*/api/v1/sync/status", () => HttpResponse.json({ running: false })),
  http.get("*/api/v1/config", () =>
    HttpResponse.json({
      enable_text_search: false,
      faiss_index_type: "flat",
      auto_upgrade_enabled: true,
      auto_save_interval_s: 120,
      batch_size: 64,
      top_k: 100,
      nprobe: 16,
      hnsw_ef_search: 128,
      dhash_threshold: 10,
      phash_threshold: 12,
      ssim_threshold: 0.9,
    })
  ),
  http.post("*/api/v1/search/text", () =>
    HttpResponse.json({
      query: "blue cape",
      count: 1,
      query_time_ms: 12.5,
      results: [
        {
          id: 0,
          filename: "blue_cape.png",
          distance: 0.25,
          datasource: "cape",
          path: "/capes/blue_cape.png",
          dhash_hex: "0",
          phash_hex: "0",
        },
      ],
    })
  )
);

beforeAll(() => server.listen());
afterEach(() => server.resetHandlers());
afterAll(() => server.close());

function renderRoute(route: string) {
  return render(
    <MemoryRouter initialEntries={[route]}>
      <SessionProvider>
        <AppRoutes />
      </SessionProvider>
    </MemoryRouter>
  );
}

describe("Text search deployment toggle UI gating", () => {
  it("hides Text Search (CLIP) when health reports text_search_enabled=false", async () => {
    renderRoute("/search");

    await waitFor(() => {
      expect(screen.getByText(/Drop an image here/i)).toBeInTheDocument();
    });
    expect(screen.queryByRole("button", { name: /Text Search \(CLIP\)/i })).not.toBeInTheDocument();
  });

  it("shows Text Search (CLIP) and executes text search when text_search_enabled=true", async () => {
    server.use(
      http.get("*/api/v1/health", () =>
        HttpResponse.json({
          status: "ok",
          indexed_count: 2,
          model_loaded: true,
          index_type: "IndexFlatL2",
          device: "cpu",
          model_name: "ViT-B-32",
          gpu_name: "",
          faiss_gpu_enabled: false,
          faiss_index_type: "flat",
          text_search_enabled: true,
          backfill_running: false,
          pending_embeddings: 0,
          batch_size: 64,
          auto_upgrade_enabled: true,
          auto_save_interval_s: 120,
        })
      )
    );

    renderRoute("/search");

    const textToggle = await screen.findByRole("button", { name: /Text Search \(CLIP\)/i });
    fireEvent.click(textToggle);

    fireEvent.click(screen.getByRole("button", { name: /^Cape$/i }));
    const input = screen.getByPlaceholderText(/cat sitting on a laptop/i);
    fireEvent.change(input, { target: { value: "blue cape" } });
    fireEvent.click(screen.getByRole("button", { name: /Search with Text/i }));

    await waitFor(() => {
      expect(screen.getByText("blue_cape.png")).toBeInTheDocument();
    });
  });

  it("shows Disabled CLIP Model badge on Manage page when text search is off", async () => {
    renderRoute("/manage");

    await waitFor(() => {
      expect(screen.getByText("Disabled")).toBeInTheDocument();
    });
    expect(screen.getByText("TWIN_ENABLE_TEXT_SEARCH=false")).toBeInTheDocument();
    expect(screen.queryByText("Offline")).not.toBeInTheDocument();
  });
});
