import { useState, useRef } from "react";
import { type AssetRef, assetImageUrl } from "../assets/assetRef";
import { useModalDialog } from "../hooks/useModalDialog";
import { ZoomCanvas, type ImageDimensions } from "./ZoomCanvas";

export interface AssetPreviewModalProps {
  asset: AssetRef | null;
  extraMeta?: { label: string; value: string }[];
  onClose: () => void;
  onAddToCompare?: (asset: AssetRef, slot: "reference" | "candidate") => void;
  onSearchWithAsset?: (asset: AssetRef) => void;
}

export function AssetPreviewModal({
  asset,
  extraMeta = [],
  onClose,
  onAddToCompare,
  onSearchWithAsset,
}: AssetPreviewModalProps) {
  const [dims, setDims] = useState<ImageDimensions | null>(null);
  const modalRef = useRef<HTMLDivElement>(null);

  useModalDialog({
    open: asset !== null,
    onClose,
    containerRef: modalRef,
  });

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
        tabIndex={-1}
        className="bg-white rounded-xl w-[min(95vw,900px)] max-h-[92vh] flex flex-col shadow-2xl overflow-hidden border border-hairline"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex justify-between items-center px-6 py-4 border-b border-hairline bg-surface-soft">
          <div>
            <h2 id="asset-preview-title" className="text-base font-semibold text-ink truncate max-w-[680px]">
              {asset.filename}
            </h2>
            <p className="text-xs text-stone mt-0.5">
              Datasource: <span className="font-medium uppercase text-slate">{asset.datasource}</span>
            </p>
          </div>
          <button
            type="button"
            aria-label="Close modal"
            className="text-2xl text-steel hover:bg-hairline px-2.5 py-1 rounded-full cursor-pointer transition-colors leading-none"
            onClick={onClose}
          >
            ×
          </button>
        </div>

        {/* Body content */}
        <div className="flex-1 overflow-y-auto p-6 flex flex-col gap-5">
          <div className="h-[360px] border border-hairline rounded-lg overflow-hidden flex flex-col shadow-sm">
            <ZoomCanvas key={imgSrc} src={imgSrc} alt={asset.filename} onMeta={setDims} />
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
                  className="px-3.5 py-2 bg-white border border-hairline rounded-full text-xs font-medium text-ink hover:bg-hairline transition-colors shadow-xs cursor-pointer"
                  onClick={() => onAddToCompare(asset, "reference")}
                >
                  Set as Reference
                </button>
                <button
                  type="button"
                  className="px-3.5 py-2 bg-white border border-hairline rounded-full text-xs font-medium text-ink hover:bg-hairline transition-colors shadow-xs cursor-pointer"
                  onClick={() => onAddToCompare(asset, "candidate")}
                >
                  Set as Candidate
                </button>
              </>
            )}
            {onSearchWithAsset && (
              <button
                type="button"
                className="px-4 py-2 bg-brand-green text-brand-teal-deep rounded-full text-xs font-semibold hover:bg-brand-green-hover transition-colors shadow-xs cursor-pointer"
                onClick={() => onSearchWithAsset(asset)}
              >
                Search with this Image
              </button>
            )}
          </div>
          <button
            type="button"
            className="px-4 py-2 bg-surface text-slate border border-hairline rounded-full text-xs font-medium hover:bg-hairline transition-colors cursor-pointer"
            onClick={onClose}
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
