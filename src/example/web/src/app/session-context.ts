import { createContext, useContext } from "react";
import type React from "react";
import type {
  DiscoverParams,
  DiscoverResponse,
  SearchResponse,
  TextSearchResponse,
  DatasourceType,
} from "../shared/api/twin";
import type { AssetRef } from "../shared/assets/assetRef";

export const DEFAULT_DISCOVER_PARAMS: DiscoverParams = {
  datasource: "skin",
  mode: "confirmed",
  max_batches: 5,
  batch_size: 5,
  max_probes: 200,
  seed_strategy: "random",
};

export interface SessionContextType {
  params: DiscoverParams;
  lastRunParams: DiscoverParams | null;
  result: DiscoverResponse | null;
  clientElapsedMs: number | null;
  ranAt: string | null;
  loading: boolean;
  error: string | null;
  aborted: boolean;
  textSearchEnabled: boolean;
  healthLoaded: boolean;
  setDiscoverParams: React.Dispatch<React.SetStateAction<DiscoverParams>>;
  runDiscover: (overrideParams?: DiscoverParams) => Promise<void>;
  cancelDiscover: () => void;

  searchMode: "image" | "text";
  textPrompt: string;
  textDatasource: DatasourceType;
  file: File | null;
  previewUrl: string | null;
  sourceAsset: AssetRef | null;
  pendingAutoSearchAsset: AssetRef | null;
  imageResults: SearchResponse | null;
  textResults: TextSearchResponse | null;
  activeResultMode: "image" | "text";
  setSearchMode: (mode: "image" | "text") => void;
  setTextPrompt: (prompt: string) => void;
  setTextDatasource: (ds: DatasourceType) => void;
  setQueryFile: (file: File | null, sourceAsset?: AssetRef | null) => void;
  setImageResults: (res: SearchResponse | null) => void;
  setTextResults: (res: TextSearchResponse | null) => void;
  setActiveResultMode: (mode: "image" | "text") => void;
  queueSearchWithAsset: (asset: AssetRef) => void;
  consumePendingAutoSearch: () => AssetRef | null;
  invalidateResults: () => void;

  compareReference: AssetRef | null;
  compareCandidate: AssetRef | null;
  compareOpen: boolean;
  setCompareReference: (asset: AssetRef | null) => void;
  setCompareCandidate: (asset: AssetRef | null) => void;
  openComparePair: (refAsset: AssetRef, candAsset: AssetRef) => void;
  swapCompare: () => void;
  clearCompare: () => void;
  setCompareOpen: (open: boolean) => void;
}

export const SessionContext = createContext<SessionContextType | null>(null);

export function useSession(): SessionContextType {
  const ctx = useContext(SessionContext);
  if (!ctx) {
    throw new Error("useSession must be used within a SessionProvider");
  }
  return ctx;
}
