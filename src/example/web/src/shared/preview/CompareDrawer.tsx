import React, { useState, useEffect, useRef } from "react";
import { type AssetRef, assetImageUrl } from "../assets/assetRef";
import { ZoomCanvas, type ZoomState } from "./ZoomCanvas";

export interface CompareDrawerProps {
  open: boolean;
  reference: AssetRef | null;
  candidate: AssetRef | null;
  onClose: () => void;
  onSwap: () => void;
  onClearSlot: (slot: "reference" | "candidate") => void;
  onSearchWithAsset: (asset: AssetRef) => void;
}

export function CompareDrawer({
  open,
  reference,
  candidate,
  onClose,
  onSwap,
  onClearSlot,
  onSearchWithAsset,
}: CompareDrawerProps) {
  const modalRef = useRef<HTMLDivElement>(null);
  const previouslyFocusedRef = useRef<HTMLElement | null>(null);

  // Linked zoom state for synchronized comparison
  const [linkedZoom, setLinkedZoom] = useState(true);
  const [sharedZoomState, setSharedZoomState] = useState<ZoomState>({
    zoom: 1,
    pan: { x: 0, y: 0 },
  });

  const [refZoomState, setRefZoomState] = useState<ZoomState>({
    zoom: 1,
    pan: { x: 0, y: 0 },
  });
  const [candZoomState, setCandZoomState] = useState<ZoomState>({
    zoom: 1,
    pan: { x: 0, y: 0 },
  });

  const [background, setBackground] = useState<"checkerboard" | "surface">("checkerboard");

  useEffect(() => {
    if (!open) return;
    previouslyFocusedRef.current = document.activeElement as HTMLElement | null;
    const el = modalRef.current;
    if (el) {
      const focusable = el.querySelectorAll<HTMLElement>(
        'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
      );
      if (focusable.length > 0) focusable[0].focus();
    }

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      if (previouslyFocusedRef.current && typeof previouslyFocusedRef.current.focus === "function") {
        previouslyFocusedRef.current.focus();
      }
    };
  }, [open, onClose]);

  if (!open) return null;

  // Pairwise metrics honesty gate check
  let hasPairwiseMetrics = false;
  let metricsSourceNote = "";
  let pairwiseData: {
    diffRatio?: number;
    phashDistance?: number;
    dhashDistance?: number;
    verifierScore?: number;
    matchLevel?: string;
  } = {};

  if (reference && candidate) {
    const refMetrics = reference.metrics;
    const candMetrics = candidate.metrics;

    if (
      candMetrics?.source === "discover" &&
      candMetrics.seedFilename === reference.filename &&
      candidate.datasource === reference.datasource
    ) {
      hasPairwiseMetrics = true;
      metricsSourceNote = "Server DiffMaskVerifier (Discover batch)";
      pairwiseData = {
        diffRatio: candMetrics.diffRatio,
        phashDistance: candMetrics.phashDistance,
        dhashDistance: candMetrics.dhashDistance,
        verifierScore: candMetrics.verifierScore,
        matchLevel: candMetrics.matchLevel,
      };
    } else if (
      refMetrics?.source === "discover" &&
      refMetrics.seedFilename === candidate.filename &&
      reference.datasource === candidate.datasource
    ) {
      hasPairwiseMetrics = true;
      metricsSourceNote = "Server DiffMaskVerifier (Discover batch)";
      pairwiseData = {
        diffRatio: refMetrics.diffRatio,
        phashDistance: refMetrics.phashDistance,
        dhashDistance: refMetrics.dhashDistance,
        verifierScore: refMetrics.verifierScore,
        matchLevel: refMetrics.matchLevel,
      };
    }
  }

  return (
    <div
      className="fixed inset-0 bg-brand-teal-deep/60 backdrop-blur-xs flex items-center justify-center z-50 p-4"
      onClick={onClose}
    >
      <div
        ref={modalRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="compare-drawer-title"
        className="bg-white rounded-xl w-[min(98vw,1280px)] max-h-[95vh] flex flex-col shadow-2xl overflow-hidden border border-hairline"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex justify-between items-center px-6 py-4 border-b border-hairline bg-surface-soft shrink-0 flex-wrap gap-3">
          <div>
            <h2 id="compare-drawer-title" className="text-base font-semibold text-ink">
              Side-by-Side Asset Comparison
            </h2>
            <p className="text-xs text-stone mt-0.5">
              Compare reference seed with candidate asset and inspect server pairwise verification metrics.
            </p>
          </div>

          <div className="flex items-center gap-2 flex-wrap">
            <button
              type="button"
              className="px-3 py-1.5 bg-white border border-hairline rounded-lg text-xs font-medium text-slate hover:bg-hairline transition-colors cursor-pointer shadow-xs flex items-center gap-1.5"
              onClick={() => setLinkedZoom((l) => !l)}
            >
              <span className={`w-2 h-2 rounded-full ${linkedZoom ? "bg-brand-green" : "bg-stone"}`} />
              Linked Zoom: {linkedZoom ? "ON" : "OFF"}
            </button>
            <button
              type="button"
              className="px-3 py-1.5 bg-white border border-hairline rounded-lg text-xs font-medium text-slate hover:bg-hairline transition-colors cursor-pointer shadow-xs"
              onClick={() => {
                const reset = { zoom: 1, pan: { x: 0, y: 0 } };
                setSharedZoomState(reset);
                setRefZoomState(reset);
                setCandZoomState(reset);
              }}
            >
              Reset View
            </button>
            <button
              type="button"
              className="px-3 py-1.5 bg-white border border-hairline rounded-lg text-xs font-medium text-slate hover:bg-hairline transition-colors cursor-pointer shadow-xs"
              onClick={() => setBackground((b) => (b === "checkerboard" ? "surface" : "checkerboard"))}
            >
              Bg: {background === "checkerboard" ? "Checker" : "Solid"}
            </button>
            <button
              type="button"
              className="px-3 py-1.5 bg-brand-teal text-white rounded-lg text-xs font-medium hover:bg-brand-teal-deep transition-colors cursor-pointer shadow-xs"
              onClick={onSwap}
              disabled={!reference && !candidate}
            >
              Swap Sides ⇄
            </button>
            <button
              type="button"
              aria-label="Close comparison drawer"
              className="text-2xl text-steel hover:bg-hairline px-2.5 py-1 rounded-lg cursor-pointer transition-colors leading-none ml-2"
              onClick={onClose}
            >
              ×
            </button>
          </div>
        </div>

        {/* Content body */}
        <div className="flex-1 overflow-y-auto p-6 flex flex-col gap-6">
          {/* Responsive 2-column grid */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {/* Reference Pane */}
            <div className="flex flex-col border border-hairline rounded-xl overflow-hidden bg-surface-soft shadow-xs">
              <div className="flex justify-between items-center px-4 py-3 bg-white border-b border-hairline">
                <div>
                  <span className="text-[11px] font-semibold uppercase tracking-wider text-brand-teal bg-brand-green-soft px-2 py-0.5 rounded-full mr-2">
                    Reference
                  </span>
                  <span className="text-xs font-semibold text-ink truncate max-w-[200px]" title={reference?.filename}>
                    {reference ? reference.filename : "Empty Slot"}
                  </span>
                </div>
                {reference && (
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      className="px-2.5 py-1 bg-surface border border-hairline rounded text-[11px] font-medium text-slate hover:bg-hairline cursor-pointer"
                      onClick={() => onSearchWithAsset(reference)}
                    >
                      Search with this
                    </button>
                    <button
                      type="button"
                      className="px-2 py-1 bg-danger-soft text-danger border border-danger/30 rounded text-[11px] font-medium hover:bg-danger/10 cursor-pointer"
                      onClick={() => onClearSlot("reference")}
                    >
                      Clear
                    </button>
                  </div>
                )}
              </div>
              <div className="h-[320px] flex flex-col bg-surface">
                {reference ? (
                  <ZoomCanvas
                    src={assetImageUrl(reference)}
                    alt={reference.filename}
                    background={background}
                    zoomState={linkedZoom ? sharedZoomState : refZoomState}
                    onZoomStateChange={linkedZoom ? setSharedZoomState : setRefZoomState}
                  />
                ) : (
                  <div className="flex-1 flex flex-col items-center justify-center p-6 text-stone text-xs">
                    <p>No reference asset selected.</p>
                    <p className="text-[11px] mt-1 text-muted">Use "Set as Reference" from search or preview.</p>
                  </div>
                )}
              </div>
              {reference && (
                <div className="px-4 py-2.5 bg-white border-t border-hairline text-[11px] text-stone flex justify-between">
                  <span>Datasource: <strong className="text-slate uppercase">{reference.datasource}</strong></span>
                  <span>ID: <strong className="font-mono text-slate">{reference.id ?? "—"}</strong></span>
                </div>
              )}
            </div>

            {/* Candidate Pane */}
            <div className="flex flex-col border border-hairline rounded-xl overflow-hidden bg-surface-soft shadow-xs">
              <div className="flex justify-between items-center px-4 py-3 bg-white border-b border-hairline">
                <div>
                  <span className="text-[11px] font-semibold uppercase tracking-wider text-accent-orange bg-accent-orange/10 px-2 py-0.5 rounded-full mr-2">
                    Candidate
                  </span>
                  <span className="text-xs font-semibold text-ink truncate max-w-[200px]" title={candidate?.filename}>
                    {candidate ? candidate.filename : "Empty Slot"}
                  </span>
                </div>
                {candidate && (
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      className="px-2.5 py-1 bg-surface border border-hairline rounded text-[11px] font-medium text-slate hover:bg-hairline cursor-pointer"
                      onClick={() => onSearchWithAsset(candidate)}
                    >
                      Search with this
                    </button>
                    <button
                      type="button"
                      className="px-2 py-1 bg-danger-soft text-danger border border-danger/30 rounded text-[11px] font-medium hover:bg-danger/10 cursor-pointer"
                      onClick={() => onClearSlot("candidate")}
                    >
                      Clear
                    </button>
                  </div>
                )}
              </div>
              <div className="h-[320px] flex flex-col bg-surface">
                {candidate ? (
                  <ZoomCanvas
                    src={assetImageUrl(candidate)}
                    alt={candidate.filename}
                    background={background}
                    zoomState={linkedZoom ? sharedZoomState : candZoomState}
                    onZoomStateChange={linkedZoom ? setSharedZoomState : setCandZoomState}
                  />
                ) : (
                  <div className="flex-1 flex flex-col items-center justify-center p-6 text-stone text-xs">
                    <p>No candidate asset selected.</p>
                    <p className="text-[11px] mt-1 text-muted">Use "Set as Candidate" from search or preview.</p>
                  </div>
                )}
              </div>
              {candidate && (
                <div className="px-4 py-2.5 bg-white border-t border-hairline text-[11px] text-stone flex justify-between">
                  <span>Datasource: <strong className="text-slate uppercase">{candidate.datasource}</strong></span>
                  <span>ID: <strong className="font-mono text-slate">{candidate.id ?? "—"}</strong></span>
                </div>
              )}
            </div>
          </div>

          {/* Pairwise Metrics Honesty Gate Section */}
          <div className="bg-surface rounded-xl p-5 border border-hairline shadow-xs">
            <div className="flex items-center justify-between mb-3 flex-wrap gap-2">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-stone">
                Pairwise Verification Metrics
              </h3>
              {hasPairwiseMetrics ? (
                <span className="text-[11px] font-medium text-brand-green-dark bg-brand-green-soft px-2.5 py-0.5 rounded-full">
                  {metricsSourceNote}
                </span>
              ) : (
                <span className="text-[11px] font-medium text-warning-text bg-warning-bg px-2.5 py-0.5 rounded-full border border-warning-text/20">
                  未计算成对指标 (No pairwise server metrics computed)
                </span>
              )}
            </div>

            {hasPairwiseMetrics ? (
              <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-4 pt-1">
                <div className="bg-white p-3 rounded-lg border border-hairline">
                  <span className="text-[11px] text-stone block">Diff Ratio</span>
                  <span className="text-sm font-mono font-semibold text-ink mt-0.5 block">
                    {pairwiseData.diffRatio !== undefined ? `${(pairwiseData.diffRatio * 100).toFixed(2)}%` : "—"}
                  </span>
                </div>
                <div className="bg-white p-3 rounded-lg border border-hairline">
                  <span className="text-[11px] text-stone block">pHash Distance</span>
                  <span className="text-sm font-mono font-semibold text-ink mt-0.5 block">
                    {pairwiseData.phashDistance !== undefined ? `${pairwiseData.phashDistance} / 64` : "—"}
                  </span>
                </div>
                <div className="bg-white p-3 rounded-lg border border-hairline">
                  <span className="text-[11px] text-stone block">dHash Distance</span>
                  <span className="text-sm font-mono font-semibold text-ink mt-0.5 block">
                    {pairwiseData.dhashDistance !== undefined ? `${pairwiseData.dhashDistance} / 64` : "—"}
                  </span>
                </div>
                <div className="bg-white p-3 rounded-lg border border-hairline">
                  <span className="text-[11px] text-stone block">Verifier Score</span>
                  <span className="text-sm font-mono font-semibold text-ink mt-0.5 block">
                    {pairwiseData.verifierScore !== undefined ? pairwiseData.verifierScore.toFixed(4) : "—"}
                  </span>
                </div>
                <div className="bg-white p-3 rounded-lg border border-hairline col-span-2 sm:col-span-1">
                  <span className="text-[11px] text-stone block">Match Level</span>
                  <span className="text-xs font-semibold uppercase mt-1 block">
                    {pairwiseData.matchLevel ? (
                      <span
                        className={`inline-block px-2 py-0.5 rounded text-white ${
                          pairwiseData.matchLevel === "confirmed"
                            ? "bg-brand-green-dark"
                            : pairwiseData.matchLevel === "suspected"
                            ? "bg-accent-orange"
                            : "bg-steel"
                        }`}
                      >
                        {pairwiseData.matchLevel}
                      </span>
                    ) : (
                      "—"
                    )}
                  </span>
                </div>
              </div>
            ) : (
              <p className="text-xs text-slate py-2 leading-relaxed">
                Pairwise metrics are only displayed when comparing a discover batch candidate against its verified seed filename and matching datasource. Arbitrary asset pairings do not compute server diff masks or hash distances.
              </p>
            )}
          </div>
        </div>

        {/* Footer */}
        <div className="flex justify-end px-6 py-4 border-t border-hairline bg-surface-soft shrink-0">
          <button
            type="button"
            className="px-4 py-2 bg-surface text-slate border border-hairline rounded-lg text-xs font-medium hover:bg-hairline transition-colors cursor-pointer"
            onClick={onClose}
          >
            Close Comparison
          </button>
        </div>
      </div>
    </div>
  );
}
