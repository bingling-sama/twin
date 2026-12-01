import React, { useState, useEffect, useRef } from "react";
import { type AssetRef, assetImageUrl } from "../assets/assetRef";
import { ZoomCanvas, type ImageDimensions } from "./ZoomCanvas";

export interface AssetPreviewModalProps {
  asset: AssetRef | null;
  extraMeta?: { label: string; value: string }[];
  preprocessNote?: string;
  onClose: () => void;
  onAddToCompare?: (asset: AssetRef, slot: "reference" | "candidate") => void;
  onSearchWithAsset?: (asset: AssetRef) => void;
}

export function AssetPreviewModal({
  asset,
  extraMeta = [],
  preprocessNote,
  onClose,
  onAddToCompare,
  onSearchWithAsset,
}: AssetPreviewModalProps) {
  const [dims, setDims] = useState<ImageDimensions | null>(null);
  const modalRef = useRef<HTMLDivElement>(null);
  const previouslyFocusedRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    previouslyFocusedRef.current = document.activeElement as HTMLElement | null;
    const modalEl = modalRef.current;
    if (modalEl) {
      const focusable = modalEl.querySelectorAll<HTMLElement>(
        'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
      );
      if (focusable.length > 0) {
        focusable[0].focus();
      }
    }

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      if (previouslyFocusedRef.current && typeof previouslyFocusedRef.current.focus === "function") {
        previouslyFocusedRef.current.focus();
      }
    };
  }, [onClose]);

  if (!asset) return null;

  const imgSrc = assetImageUrl(asset);

  return (
    <div
      className="fixed inset-0 bg-brand-teal-deep/60 backdrop-blur-xs flex items-center justify-center z-50 p-4"
      onClick={onClose}
    >
      <div
        ref={modalRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="asset-preview-title"
        className="bg-white rounded-xl w-[min(95vw,900px)] max-h-[92vh] flex flex-col shadow-2xl overflow-hidden border border-hairline"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex justify-between items-center px-6 py-4 border-b border-hairline bg-surface-soft">
          <div>
            <h2 id="asset-preview-title" className="text-base font-semibold text-ink truncate max-w-[680px]">
              {asset.filename}
            </h2>
            <p className="text-xs text-stone mt-0.5">Datasource: <span className="font-medium uppercase text-slate">{asset.datasource}</span></p>
          </div>
          <button
            type="button"
            aria-label="Close modal"
            className="text-2xl text-steel hover:bg-hairline px-2.5 py-1 rounded-lg cursor-pointer transition-colors leading-none"
            onClick={onClose}
          >
            ×
          </button>
        </div>

        {/* Body content */}
        <div className="flex-1 overflow-y-auto p-6 flex flex-col gap-5">
          {preprocessNote && (
            <div className="bg-warning-bg border border-warning-text/30 text-warning-text px-4 py-3 rounded-lg text-xs leading-relaxed flex items-start gap-2">
              <svg className="w-4 h-4 shrink-0 mt-0.5 text-warning-text" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
              </svg>
              <span>{preprocessNote}</span>
            </div>
          )}

          <div className="h-[360px] border border-hairline rounded-lg overflow-hidden flex flex-col shadow-sm">
            <ZoomCanvas src={imgSrc} alt={asset.filename} onMeta={setDims} />
          </div>

          <div className="bg-surface rounded-lg p-4 border border-hairline">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-stone mb-3">Asset Metadata & Hashes</h3>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-y-2 gap-x-6 text-[13px]">
              <div className="flex justify-between border-b border-hairline/60 pb-1.5">
                <span className="text-stone">Dimensions</span>
                <span className="font-mono text-ink font-medium">
                  {dims ? `${dims.width} × ${dims.height} px` : "—"}
                </span>
              </div>
              <div className="flex justify-between border-b border-hairline/60 pb-1.5">
                <span className="text-stone">Datasource</span>
                <span className="font-mono text-ink font-medium uppercase">{asset.datasource}</span>
              </div>
              <div className="flex justify-between border-b border-hairline/60 pb-1.5">
                <span className="text-stone">ID</span>
                <span className="font-mono text-ink font-medium">{asset.id !== undefined ? asset.id : "—"}</span>
              </div>
              <div className="flex justify-between border-b border-hairline/60 pb-1.5">
                <span className="text-stone">Path</span>
                <span className="font-mono text-xs text-ink truncate max-w-[240px]" title={asset.path}>
                  {asset.path || "—"}
                </span>
              </div>
              <div className="flex justify-between border-b border-hairline/60 pb-1.5">
                <span className="text-stone">dHash</span>
                <span className="font-mono text-xs text-ink">{asset.dhashHex || "—"}</span>
              </div>
              <div className="flex justify-between border-b border-hairline/60 pb-1.5">
                <span className="text-stone">pHash</span>
                <span className="font-mono text-xs text-ink">{asset.phashHex || "—"}</span>
              </div>

              {extraMeta.map((item, idx) => (
                <div key={idx} className="flex justify-between border-b border-hairline/60 pb-1.5">
                  <span className="text-stone">{item.label}</span>
                  <span className="font-mono text-xs text-ink">{item.value || "—"}</span>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Footer Actions */}
        <div className="flex items-center justify-between px-6 py-4 border-t border-hairline bg-surface-soft flex-wrap gap-3">
          <div className="flex items-center gap-2 flex-wrap">
            {onAddToCompare && (
              <>
                <button
                  type="button"
                  className="px-3 py-2 bg-white border border-hairline rounded-lg text-xs font-medium text-ink hover:bg-hairline transition-colors shadow-xs cursor-pointer"
                  onClick={() => onAddToCompare(asset, "reference")}
                >
                  Set as Reference
                </button>
                <button
                  type="button"
                  className="px-3 py-2 bg-white border border-hairline rounded-lg text-xs font-medium text-ink hover:bg-hairline transition-colors shadow-xs cursor-pointer"
                  onClick={() => onAddToCompare(asset, "candidate")}
                >
                  Set as Candidate
                </button>
              </>
            )}
            {onSearchWithAsset && (
              <button
                type="button"
                className="px-3 py-2 bg-brand-green text-brand-teal-deep rounded-lg text-xs font-semibold hover:bg-brand-green-hover transition-colors shadow-xs cursor-pointer"
                onClick={() => onSearchWithAsset(asset)}
              >
                Search with this Image
              </button>
            )}
          </div>
          <button
            type="button"
            className="px-4 py-2 bg-surface text-slate border border-hairline rounded-lg text-xs font-medium hover:bg-hairline transition-colors cursor-pointer"
            onClick={onClose}
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
