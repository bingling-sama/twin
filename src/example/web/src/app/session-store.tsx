import React, { useState, useRef, useEffect, useCallback, useMemo } from "react";
import {
  DiscoverParams,
  DiscoverResponse,
  SearchResponse,
  TextSearchResponse,
  DatasourceType,
  discoverBatches,
  getHealth,
} from "../shared/api/twin";
import { isAbortError, getErrorMessage } from "../shared/api/errors";
import { AssetRef } from "../shared/assets/assetRef";
import {
  DEFAULT_DISCOVER_PARAMS,
  SessionContext,
  type SessionContextType,
} from "./session-context";

export interface SessionProviderProps {
  children: React.ReactNode;
}

export function SessionProvider({ children }: SessionProviderProps) {
  // ── Discover State ──────────────────────────────────────────────────
  const [params, setDiscoverParamsState] = useState<DiscoverParams>(DEFAULT_DISCOVER_PARAMS);
  const [lastRunParams, setLastRunParams] = useState<DiscoverParams | null>(null);
  const [result, setResult] = useState<DiscoverResponse | null>(null);
  const [clientElapsedMs, setClientElapsedMs] = useState<number | null>(null);
  const [ranAt, setRanAt] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [aborted, setAborted] = useState<boolean>(false);

  const abortRef = useRef<AbortController | null>(null);
  const requestIdRef = useRef<number>(0);

  const setDiscoverParams: React.Dispatch<React.SetStateAction<DiscoverParams>> = useCallback((next) => {
    setDiscoverParamsState(next);
  }, []);

  const runDiscover = useCallback(
    async (overrideParams?: DiscoverParams) => {
      if (abortRef.current) {
        abortRef.current.abort();
      }
      const controller = new AbortController();
      abortRef.current = controller;

      const reqId = ++requestIdRef.current;
      const targetParams = overrideParams || params;

      setLoading(true);
      setError(null);
      setAborted(false);

      const startTime = performance.now();
      try {
        const data = await discoverBatches(targetParams, controller.signal);
        const elapsed = performance.now() - startTime;

        if (reqId === requestIdRef.current) {
          setResult(data);
          setLastRunParams(targetParams);
          setClientElapsedMs(elapsed);
          setRanAt(new Date().toISOString());
          setLoading(false);
        }
      } catch (err) {
        if (reqId === requestIdRef.current) {
          if (isAbortError(err)) {
            setLoading(false);
            setAborted(true);
          } else {
            setLoading(false);
            setError(getErrorMessage(err));
          }
        }
      }
    },
    [params]
  );

  const cancelDiscover = useCallback(() => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setLoading(false);
    setAborted(true);
  }, []);

  // ── Deployment Capabilities ─────────────────────────────────────────
  const [textSearchEnabled, setTextSearchEnabled] = useState<boolean>(false);
  const [healthLoaded, setHealthLoaded] = useState<boolean>(false);

  // ── Search State ────────────────────────────────────────────────────
  const [searchMode, setSearchModeState] = useState<"image" | "text">("image");
  const setSearchMode = useCallback(
    (mode: "image" | "text") => {
      if (mode === "text" && !textSearchEnabled) {
        setSearchModeState("image");
        return;
      }
      setSearchModeState(mode);
    },
    [textSearchEnabled]
  );

  useEffect(() => {
    let active = true;
    void getHealth()
      .then((h) => {
        if (!active) return;
        const enabled = Boolean(h.text_search_enabled);
        setTextSearchEnabled(enabled);
        setHealthLoaded(true);
        if (!enabled) {
          setSearchModeState("image");
        }
      })
      .catch(() => {
        if (active) {
          setTextSearchEnabled(false);
          setHealthLoaded(true);
        }
      });
    return () => {
      active = false;
    };
  }, []);
  const [textPrompt, setTextPrompt] = useState<string>("");
  const [textDatasource, setTextDatasource] = useState<DatasourceType>("skin");
  const [file, setFileState] = useState<File | null>(null);
  const [previewUrl, setPreviewUrlState] = useState<string | null>(null);
  const [sourceAsset, setSourceAsset] = useState<AssetRef | null>(null);
  const [pendingAutoSearchAsset, setPendingAutoSearchAsset] = useState<AssetRef | null>(null);
  const [imageResults, setImageResults] = useState<SearchResponse | null>(null);
  const [textResults, setTextResults] = useState<TextSearchResponse | null>(null);
  const [activeResultMode, setActiveResultMode] = useState<"image" | "text">("image");

  const previewUrlRef = useRef<string | null>(null);

  const setQueryFile = useCallback((newFile: File | null, newSourceAsset?: AssetRef | null) => {
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = null;
    }
    setFileState(newFile);
    if (newFile) {
      const url = URL.createObjectURL(newFile);
      previewUrlRef.current = url;
      setPreviewUrlState(url);
    } else {
      setPreviewUrlState(null);
    }
    if (newSourceAsset !== undefined) {
      setSourceAsset(newSourceAsset);
    }
  }, []);

  const queueSearchWithAsset = useCallback(
    (asset: AssetRef) => {
      setPendingAutoSearchAsset(asset);
      setSearchMode("image");
    },
    [setSearchMode]
  );

  const consumePendingAutoSearch = useCallback((): AssetRef | null => {
    const asset = pendingAutoSearchAsset;
    if (asset) {
      setPendingAutoSearchAsset(null);
    }
    return asset;
  }, [pendingAutoSearchAsset]);

  // ── Compare State ───────────────────────────────────────────────────
  const [compareReference, setCompareReference] = useState<AssetRef | null>(null);
  const [compareCandidate, setCompareCandidate] = useState<AssetRef | null>(null);
  const [compareOpen, setCompareOpen] = useState<boolean>(false);

  const openComparePair = useCallback((refAsset: AssetRef, candAsset: AssetRef) => {
    setCompareReference(refAsset);
    setCompareCandidate(candAsset);
    setCompareOpen(true);
  }, []);

  const swapCompare = useCallback(() => {
    setCompareReference(compareCandidate);
    setCompareCandidate(compareReference);
  }, [compareReference, compareCandidate]);

  const clearCompare = useCallback(() => {
    setCompareReference(null);
    setCompareCandidate(null);
    setCompareOpen(false);
  }, []);

  const invalidateResults = useCallback(() => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    requestIdRef.current++;
    setLoading(false);
    setResult(null);
    setLastRunParams(null);
    setClientElapsedMs(null);
    setRanAt(null);
    setImageResults(null);
    setTextResults(null);
    setSourceAsset(null);
    setPendingAutoSearchAsset(null);
  }, []);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (abortRef.current) {
        abortRef.current.abort();
      }
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current);
        previewUrlRef.current = null;
      }
    };
  }, []);

  const value = useMemo<SessionContextType>(
    () => ({
      params,
      lastRunParams,
      result,
      clientElapsedMs,
      ranAt,
      loading,
      error,
      aborted,
      textSearchEnabled,
      healthLoaded,
      setDiscoverParams,
      runDiscover,
      cancelDiscover,

      searchMode,
      textPrompt,
      textDatasource,
      file,
      previewUrl,
      sourceAsset,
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
      queueSearchWithAsset,
      consumePendingAutoSearch,
      invalidateResults,

      compareReference,
      compareCandidate,
      compareOpen,
      setCompareReference,
      setCompareCandidate,
      openComparePair,
      swapCompare,
      clearCompare,
      setCompareOpen,
    }),
    [
      params,
      lastRunParams,
      result,
      clientElapsedMs,
      ranAt,
      loading,
      error,
      aborted,
      textSearchEnabled,
      healthLoaded,
      setDiscoverParams,
      runDiscover,
      cancelDiscover,
      searchMode,
      setSearchMode,
      textPrompt,
      textDatasource,
      file,
      previewUrl,
      sourceAsset,
      pendingAutoSearchAsset,
      imageResults,
      textResults,
      activeResultMode,
      setQueryFile,
      queueSearchWithAsset,
      consumePendingAutoSearch,
      invalidateResults,
      compareReference,
      compareCandidate,
      compareOpen,
      openComparePair,
      swapCompare,
      clearCompare,
    ]
  );

  return <SessionContext.Provider value={value}>{children}</SessionContext.Provider>;
}
