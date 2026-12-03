import React, { useState, useRef, useEffect, useCallback, type DragEvent, type ChangeEvent } from "react";
import {
  searchImage,
  searchText,
} from "../shared/api/twin";
import { getErrorMessage, isAbortError } from "../shared/api/errors";
import { AssetRef, assetImageUrl } from "../shared/assets/assetRef";
import { AssetPreviewModal } from "../shared/preview/AssetPreviewModal";
import { useSession } from "../app/session-context";

/* ------------------------------------------------------------------ */
/* Search page                                                        */
/* ------------------------------------------------------------------ */
const LEVEL_MAP: Record<string, { text: string | null; cls: string }> = {
  confirmed: { text: "CONFIRMED", cls: "bg-brand-green-dark" },
  suspected: { text: "SUSPECT", cls: "bg-accent-orange" },
  none:      { text: null, cls: "" },
};

export default function Search() {
  const session = useSession();

  const {
    textSearchEnabled,
    searchMode,
    textPrompt,
    textDatasource,
    file,
    previewUrl,
    pendingAutoSearchAsset,
    imageResults,
    textResults,
    activeResultMode,
    setSearchMode,
    setTextPrompt,
    setTextDatasource,
    setQueryFile,
    setImageResults,
    setTextResults,
    setActiveResultMode,
    consumePendingAutoSearch,
    setCompareReference,
    setCompareCandidate,
  } = session;

  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [previewModalAsset, setPreviewModalAsset] = useState<AssetRef | null>(null);
  const [previewExtraMeta, setPreviewExtraMeta] = useState<{ label: string; value: string }[]>([]);

  const fileRef = useRef<HTMLInputElement>(null);
  const searchAbortRef = useRef<AbortController | null>(null);
  const searchSeqRef = useRef<number>(0);

  const executeAssetSearch = useCallback(
    async (asset: AssetRef) => {
      if (searchAbortRef.current) {
        searchAbortRef.current.abort();
      }
      const controller = new AbortController();
      searchAbortRef.current = controller;
      const seq = ++searchSeqRef.current;

      setLoading(true);
      setError(null);
      try {
        const url = assetImageUrl(asset);
        const res = await fetch(url, { signal: controller.signal });
        if (!res.ok) {
          throw new Error(`Failed to fetch image for search: ${res.status} ${res.statusText}`);
        }
        const blob = await res.blob();
        const mime = blob.type || "image/png";
        const newFile = new File([blob], asset.filename, { type: mime });

        if (seq !== searchSeqRef.current) return;
        setQueryFile(newFile, asset);
        setSearchMode("image");

        const searchRes = await searchImage(newFile, controller.signal);
        if (seq === searchSeqRef.current) {
          setImageResults(searchRes);
          setActiveResultMode("image");
        }
      } catch (err) {
        if (seq === searchSeqRef.current && !isAbortError(err)) {
          setError(getErrorMessage(err));
        }
      } finally {
        if (seq === searchSeqRef.current) {
          setLoading(false);
        }
      }
    },
    [setQueryFile, setSearchMode, setImageResults, setActiveResultMode]
  );

  // Abort any in-flight search only when Search unmounts (not when pendingAutoSearchAsset clears)
  useEffect(() => {
    const seqRef = searchSeqRef;
    return () => {
      seqRef.current++;
      if (searchAbortRef.current) {
        searchAbortRef.current.abort();
        searchAbortRef.current = null;
      }
    };
  }, []);

  const closePreviewModal = useCallback(() => setPreviewModalAsset(null), []);

  // Handle pending auto-search asset (from Discover / Preview / Compare `"以此图搜索"`)
  useEffect(() => {
    if (!pendingAutoSearchAsset) return;
    const asset = pendingAutoSearchAsset;
    let cancelledBeforeStart = false;

    queueMicrotask(() => {
      if (cancelledBeforeStart) return;
      consumePendingAutoSearch();
      void executeAssetSearch(asset);
    });

    return () => {
      cancelledBeforeStart = true;
    };
  }, [pendingAutoSearchAsset, consumePendingAutoSearch, executeAssetSearch]);

  function accept(f: File | null) {
    if (!f) return;
    setQueryFile(f, null);
    setError(null);
    setImageResults(null);
    setTextResults(null);
  }

  function onDrop(e: DragEvent) {
    e.preventDefault();
    setDragOver(false);
    accept(e.dataTransfer?.files?.[0] ?? null);
  }

  function onChange(e: ChangeEvent<HTMLInputElement>) {
    accept(e.target?.files?.[0] ?? null);
  }

  async function handleSearch() {
    const effectiveMode = textSearchEnabled ? searchMode : "image";
    if (effectiveMode === "image") {
      if (!file) {
        setError("Select an image first.");
        return;
      }
      if (searchAbortRef.current) {
        searchAbortRef.current.abort();
      }
      const controller = new AbortController();
      searchAbortRef.current = controller;
      const seq = ++searchSeqRef.current;

      setLoading(true);
      setError(null);
      setImageResults(null);
      setTextResults(null);
      try {
        const res = await searchImage(file, controller.signal);
        if (seq === searchSeqRef.current) {
          setImageResults(res);
          setActiveResultMode("image");
        }
      } catch (err) {
        if (seq === searchSeqRef.current && !isAbortError(err)) {
          setError(getErrorMessage(err));
        }
      } finally {
        if (seq === searchSeqRef.current) {
          setLoading(false);
        }
      }
    } else {
      if (!textPrompt.trim()) {
        setError("Enter a search prompt first.");
        return;
      }
      if (searchAbortRef.current) {
        searchAbortRef.current.abort();
      }
      const controller = new AbortController();
      searchAbortRef.current = controller;
      const seq = ++searchSeqRef.current;

      setLoading(true);
      setError(null);
      setImageResults(null);
      setTextResults(null);
      try {
        const res = await searchText(textPrompt.trim(), 50, textDatasource, controller.signal);
        if (seq === searchSeqRef.current) {
          setTextResults(res);
          setActiveResultMode("text");
        }
      } catch (err) {
        if (seq === searchSeqRef.current && !isAbortError(err)) {
          setError(getErrorMessage(err));
        }
      } finally {
        if (seq === searchSeqRef.current) {
          setLoading(false);
        }
      }
    }
  }

  const zoneCls = `border-2 rounded-xl p-8 text-center cursor-pointer transition-colors ${
    dragOver
      ? "border-brand-green bg-surface-feat"
      : file
      ? "border-hairline border-solid bg-white p-3"
      : "border-dashed border-hairline-strong bg-surface"
  }`;

  return (
    <div>
      <div className="flex items-center justify-between mb-5 flex-wrap gap-4">
        <h2 className="text-[22px] font-medium text-ink">Search</h2>
        {/* Mode Toggle & Text Datasource Selector (hidden when text search is disabled) */}
        {textSearchEnabled && (
          <div className="flex items-center gap-3 flex-wrap">
            {searchMode === "text" && (
              <div className="flex items-center gap-2 bg-surface rounded-full px-3 py-1 border border-hairline">
                <span className="text-xs font-semibold text-stone">Datasource:</span>
                <button
                  type="button"
                  className={`text-xs font-semibold px-2 py-0.5 rounded cursor-pointer transition-colors ${
                    textDatasource === "skin" ? "bg-white text-ink shadow-xs" : "text-stone hover:text-slate"
                  }`}
                  onClick={() => setTextDatasource("skin")}
                >
                  Skin
                </button>
                <button
                  type="button"
                  className={`text-xs font-semibold px-2 py-0.5 rounded cursor-pointer transition-colors ${
                    textDatasource === "cape" ? "bg-white text-ink shadow-xs" : "text-stone hover:text-slate"
                  }`}
                  onClick={() => setTextDatasource("cape")}
                >
                  Cape
                </button>
              </div>
            )}

            <div className="flex bg-surface rounded-full p-1 border border-hairline">
              <button
                type="button"
                className={`px-4 py-1.5 rounded-full text-xs font-semibold cursor-pointer transition ${
                  searchMode === "image" ? "bg-white text-ink shadow-sm" : "text-slate hover:text-ink"
                }`}
                onClick={() => {
                  setSearchMode("image");
                  setError(null);
                }}
              >
                Image Search
              </button>
              <button
                type="button"
                className={`px-4 py-1.5 rounded-full text-xs font-semibold cursor-pointer transition ${
                  searchMode === "text" ? "bg-white text-ink shadow-sm" : "text-slate hover:text-ink"
                }`}
                onClick={() => {
                  setSearchMode("text");
                  setError(null);
                }}
              >
                Text Search (CLIP)
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Query Form */}
      {(!textSearchEnabled || searchMode === "image") ? (
        <div key="image-search-panel" className="flex flex-col gap-3">
          <div
            className={zoneCls}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={onDrop}
            onClick={() => fileRef.current?.click()}
          >
            <input
              key="image-file-input"
              id="search-image-file"
              name="file"
              ref={fileRef}
              type="file"
              accept="image/jpeg,image/png,image/webp,image/bmp"
              className="hidden"
              onChange={onChange}
            />
            {previewUrl ? (
              <div className="flex items-center gap-3">
                <img src={previewUrl} alt="Query preview" className="w-16 h-16 object-cover rounded-lg border border-hairline" />
                <div className="text-left flex-1 min-w-0">
                  <p className="text-sm font-medium text-ink truncate">{file?.name}</p>
                  <p className="text-xs text-muted">{file ? (file.size / 1024).toFixed(1) + " KB" : ""}</p>
                </div>
                <button
                  type="button"
                  className="text-xs text-muted hover:text-ink px-2 py-1 rounded-full hover:bg-surface cursor-pointer"
                  onClick={(e) => {
                    e.stopPropagation();
                    setQueryFile(null, null);
                  }}
                >
                  Change
                </button>
              </div>
            ) : (
              <div>
                <p className="text-sm font-medium text-ink">Drop an image here or click to browse</p>
                <p className="text-xs text-muted mt-1">JPEG, PNG, WebP, BMP up to 50MB</p>
              </div>
            )}
          </div>
          <button
            type="button"
            className="w-full py-2.5 px-4 bg-brand-green text-ink font-semibold rounded-full hover:bg-brand-green-hover transition disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer shadow-xs"
            onClick={handleSearch}
            disabled={!file || loading}
          >
            {loading ? "Searching..." : "Search Similar Images"}
          </button>
        </div>
      ) : (
        <div key="text-search-panel" className="flex flex-col gap-3">
          <div className="relative">
            <input
              key="text-prompt-input"
              id="search-text-prompt"
              name="query"
              aria-label="Text search prompt"
              type="text"
              value={textPrompt}
              onChange={(e) => setTextPrompt(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") handleSearch();
              }}
              placeholder="e.g. A cat sitting on a laptop, red sports car, snowy mountain peak..."
              className="w-full px-4 py-3 bg-white border border-hairline rounded-xl text-sm text-ink placeholder:text-muted focus:outline-none focus:border-brand-green"
            />
          </div>
          <button
            type="button"
            className="w-full py-2.5 px-4 bg-brand-green text-ink font-semibold rounded-full hover:bg-brand-green-hover transition disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer shadow-xs"
            onClick={handleSearch}
            disabled={!textPrompt.trim() || loading}
          >
            {loading ? "Searching..." : "Search with Text"}
          </button>
        </div>
      )}

      {error && (
        <div className="mt-4 p-3 bg-danger-soft border border-red-200 rounded-lg text-sm text-danger">
          {error}
        </div>
      )}

      {/* Funnel Stage Timeline (Image Search) */}
      {activeResultMode === "image" && imageResults && (
        <div className="mt-6 mb-6">
          <div className="bg-surface rounded-xl p-4 border border-hairline">
            <div className="flex items-center justify-between mb-3">
              <span className="text-xs font-semibold text-slate uppercase tracking-wider">Search Funnel Stages</span>
              <span className="text-xs font-mono text-steel">{imageResults.query_time_ms} ms total</span>
            </div>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-center">
              {Object.entries(imageResults.stages).map(([stage, info]) => {
                // Deduplicate backward-compatible stage aliases cleanly
                let displayStage = stage;
                if (stage === "faiss" && "simd_recall" in imageResults.stages) {
                  return null; // skip legacy faiss alias if simd_recall is present
                }
                if (stage === "ssim" && "verify" in imageResults.stages) {
                  return null; // skip legacy ssim alias if verify is present
                }
                if (stage === "classifier") {
                  displayStage = "classifier (texture_type / datasource)";
                }

                const stageInfo = info as Record<string, unknown>;
                const outVal = typeof stageInfo.out === "number" ? stageInfo.out : "—";
                const elapsedVal = typeof stageInfo.elapsed_ms === "number" ? `${stageInfo.elapsed_ms}ms` : "";

                return (
                  <div key={stage} className="bg-white rounded-lg p-2.5 border border-hairline">
                    <div className="text-[11px] font-semibold text-slate uppercase truncate" title={displayStage}>
                      {displayStage}
                    </div>
                    <div className="text-lg font-bold text-ink mt-0.5 font-mono">{outVal}</div>
                    <div className="text-[10px] text-muted font-mono">{elapsedVal}</div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* Image Search Results */}
      {activeResultMode === "image" && imageResults && (
        <div>
          <p className="text-sm text-slate mb-4">
            {imageResults.count} candidate{imageResults.count !== 1 ? "s" : ""} evaluated in {imageResults.query_time_ms}ms
          </p>
          {imageResults.results.length === 0 ? (
            <p className="text-muted mt-3 text-sm">No similar images found in the index.</p>
          ) : (
            <div className="grid grid-cols-[repeat(auto-fill,minmax(160px,1fr))] gap-3">
              {imageResults.results.map((r) => {
                const badge = LEVEL_MAP[r.match_level];
                const assetRef: AssetRef = {
                  id: r.id,
                  filename: r.filename,
                  datasource: (r.datasource as "skin" | "cape") || "skin",
                  path: r.path,
                  dhashHex: r.dhash_hex,
                  phashHex: r.phash_hex,
                };

                const verifierLabel = r.verifier_type ? r.verifier_type.replace("Verifier", "") : "SSIM";
                const verifierScoreVal = r.verifier_score ?? r.ssim_score;

                return (
                  <div
                    key={r.id}
                    className="bg-white border border-hairline rounded-xl overflow-hidden cursor-pointer hover:border-brand-green transition shadow-xs flex flex-col"
                    onClick={() => {
                      setPreviewModalAsset(assetRef);
                      setPreviewExtraMeta([
                        { label: "Match Level", value: r.match_level || "—" },
                        { label: "L2 Distance", value: r.distance.toFixed(6) },
                        { label: "dHash Distance", value: String(r.dhash_distance ?? "—") },
                        { label: "pHash Distance", value: String(r.phash_distance ?? "—") },
                        { label: `${verifierLabel} Score`, value: verifierScoreVal !== undefined ? verifierScoreVal.toFixed(4) : "—" },
                        { label: "Filters Passed", value: `${r.stages_passed ?? "—"} / 3` },
                        { label: "Datasource", value: r.datasource || "skin" },
                      ]);
                    }}
                  >
                    <div className="relative aspect-square bg-surface">
                      <img src={assetImageUrl(assetRef)} alt={r.filename} loading="lazy" className="w-full h-full object-contain block" />
                      {badge?.text && (
                        <span className={`absolute top-1.5 right-1.5 text-[10px] font-bold px-1.5 py-0.5 rounded-full text-white ${badge.cls}`}>
                          {badge.text}
                        </span>
                      )}
                    </div>
                    <div className="px-2.5 py-2 flex flex-col gap-1 flex-1 justify-between">
                      <div>
                        <span className="block text-xs font-medium text-ink truncate" title={r.filename}>{r.filename}</span>
                        <span className="block text-[11px] text-steel mt-0.5 font-mono">L2: {r.distance.toFixed(4)}</span>
                        <span className="block text-[11px] text-steel font-mono">
                          dHash: {r.dhash_distance} | pHash: {r.phash_distance}
                        </span>
                        <span className="block text-[11px] text-steel font-mono">
                          {verifierLabel}: {verifierScoreVal !== undefined ? verifierScoreVal.toFixed(3) : "—"} | ✓{r.stages_passed}/3
                        </span>
                      </div>
                      <div className="pt-1 border-t border-hairline flex items-center justify-between">
                        <span className="text-[10px] text-stone uppercase">{r.datasource || "skin"}</span>
                        <button
                          type="button"
                          className="text-[10px] text-brand-green-dark font-semibold hover:underline"
                          onClick={(e) => {
                            e.stopPropagation();
                            session.queueSearchWithAsset(assetRef);
                          }}
                        >
                          以此搜索
                        </button>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* Text Search Results */}
      {activeResultMode === "text" && textSearchEnabled && textResults && (
        <div>
          <p className="text-sm text-slate mb-4 flex flex-wrap items-center gap-3">
            <span>
              {textResults.count} result{textResults.count !== 1 ? "s" : ""} for <strong className="text-ink">"{textResults.query}"</strong> in {textResults.query_time_ms}ms
            </span>
            <span className="inline-block bg-surface border border-hairline px-2 py-0.5 rounded-full font-mono text-xs text-brand-green-dark">
              CLIP Semantic Recall ({textDatasource})
            </span>
          </p>

          {textResults.results.length === 0 ? (
            <p className="text-muted mt-3 text-sm">No images matched your query.</p>
          ) : (
            <div className="grid grid-cols-[repeat(auto-fill,minmax(160px,1fr))] gap-3">
              {textResults.results.map((r) => {
                const assetRef: AssetRef = {
                  id: r.id,
                  filename: r.filename,
                  datasource: (r.datasource as "skin" | "cape") || textDatasource,
                  path: r.path,
                  dhashHex: r.dhash_hex,
                  phashHex: r.phash_hex,
                };

                return (
                  <div
                    key={r.id}
                    className="bg-white border border-hairline rounded-xl overflow-hidden cursor-pointer hover:border-brand-green transition shadow-xs flex flex-col"
                    onClick={() => {
                      setPreviewModalAsset(assetRef);
                      setPreviewExtraMeta([
                        { label: "CLIP Distance", value: r.distance.toFixed(6) },
                        { label: "Datasource", value: r.datasource || textDatasource },
                        { label: "Path", value: r.path || "—" },
                        { label: "dHash Hex", value: r.dhash_hex || "—" },
                        { label: "pHash Hex", value: r.phash_hex || "—" },
                      ]);
                    }}
                  >
                    <div className="relative aspect-square bg-surface">
                      <img src={assetImageUrl(assetRef)} alt={r.filename} loading="lazy" className="w-full h-full object-contain block" />
                    </div>
                    <div className="px-2.5 py-2 flex flex-col gap-1 flex-1 justify-between">
                      <div>
                        <span className="block text-xs font-medium text-ink truncate" title={r.filename}>{r.filename}</span>
                        <span className="block text-[11px] text-steel mt-0.5 font-mono">Distance: {r.distance.toFixed(4)}</span>
                      </div>
                      <div className="pt-1 border-t border-hairline flex items-center justify-between">
                        <span className="text-[10px] text-stone uppercase">{r.datasource || textDatasource}</span>
                        <button
                          type="button"
                          className="text-[10px] text-brand-green-dark font-semibold hover:underline"
                          onClick={(e) => {
                            e.stopPropagation();
                            session.queueSearchWithAsset(assetRef);
                          }}
                        >
                          以此搜索
                        </button>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* Asset Preview Modal */}
      <AssetPreviewModal
        asset={previewModalAsset}
        extraMeta={previewExtraMeta}
        onClose={closePreviewModal}
        onAddToCompare={(asset, slot) => {
          if (slot === "reference") setCompareReference(asset);
          else setCompareCandidate(asset);
          session.setCompareOpen(true);
        }}
        onSearchWithAsset={(asset) => {
          setPreviewModalAsset(null);
          session.queueSearchWithAsset(asset);
        }}
      />
    </div>
  );
}
