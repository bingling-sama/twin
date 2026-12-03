import React, { useState, useRef, useEffect, useCallback, type MouseEvent as RMouseEvent } from "react";

export type ImageDimensions = { width: number; height: number };
export type ZoomState = { zoom: number; pan: { x: number; y: number } };

export interface ZoomCanvasProps {
  src: string;
  alt: string;
  onMeta?: (dims: ImageDimensions) => void;
  zoomState?: ZoomState;
  onZoomStateChange?: (next: ZoomState) => void;
  pixelated?: boolean;
  background?: "checkerboard" | "surface";
}

const MIN_ZOOM = 0.25;
const MAX_ZOOM = 16;
const ZOOM_STEP = 0.5;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function computeCenteredZoom(
  rect: DOMRect | undefined,
  dims: ImageDimensions | null,
  targetZoom: number
): ZoomState {
  if (!rect || rect.width <= 0 || rect.height <= 0 || !dims || dims.width <= 0 || dims.height <= 0) {
    return { zoom: targetZoom, pan: { x: 0, y: 0 } };
  }
  return {
    zoom: targetZoom,
    pan: {
      x: Math.round((rect.width - dims.width * targetZoom) / 2),
      y: Math.round((rect.height - dims.height * targetZoom) / 2),
    },
  };
}

function computeFitZoom(rect: DOMRect | undefined, dims: ImageDimensions | null): ZoomState {
  if (!rect || rect.width <= 0 || rect.height <= 0 || !dims || dims.width <= 0 || dims.height <= 0) {
    return { zoom: 1, pan: { x: 0, y: 0 } };
  }
  const pad = 24;
  const availW = Math.max(32, rect.width - pad);
  const availH = Math.max(32, rect.height - pad);
  const rawZoom = Math.min(availW / dims.width, availH / dims.height);
  const fitZoom = clamp(Number(rawZoom.toFixed(2)), MIN_ZOOM, MAX_ZOOM);
  return computeCenteredZoom(rect, dims, fitZoom);
}

export function ZoomCanvas({
  src,
  alt,
  onMeta,
  zoomState: externalZoomState,
  onZoomStateChange,
  pixelated = true,
  background = "checkerboard",
}: ZoomCanvasProps) {
  const [internalZoomState, setInternalZoomState] = useState<ZoomState>({
    zoom: 1,
    pan: { x: 0, y: 0 },
  });

  const isControlled = externalZoomState !== undefined && onZoomStateChange !== undefined;
  const currentZoomState = isControlled ? externalZoomState : internalZoomState;
  const { zoom, pan } = currentZoomState;

  const updateZoomState = useCallback(
    (updater: ZoomState | ((prev: ZoomState) => ZoomState)) => {
      const next = typeof updater === "function" ? updater(currentZoomState) : updater;
      if (isControlled) {
        onZoomStateChange(next);
      } else {
        setInternalZoomState(next);
      }
    },
    [isControlled, currentZoomState, onZoomStateChange]
  );

  const [dragging, setDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });
  const [erroredSrc, setErroredSrc] = useState<string | null>(null);
  const [naturalDims, setNaturalDims] = useState<ImageDimensions | null>(null);
  const hasError = erroredSrc === src;
  const containerRef = useRef<HTMLDivElement>(null);

  const zoomTo = useCallback(
    (newZoom: number, cx = 0.5, cy = 0.5) => {
      const z = clamp(newZoom, MIN_ZOOM, MAX_ZOOM);
      const ratio = z / zoom;
      updateZoomState((p) => {
        const rect = containerRef.current?.getBoundingClientRect();
        return rect && rect.width > 0 && rect.height > 0
          ? {
              zoom: z,
              pan: {
                x: p.pan.x * ratio + cx * rect.width * (1 - ratio),
                y: p.pan.y * ratio + cy * rect.height * (1 - ratio),
              },
            }
          : { ...p, zoom: z };
      });
    },
    [zoom, updateZoomState]
  );

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const handleWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = el.getBoundingClientRect();
      const cx = (e.clientX - rect.left) / rect.width;
      const cy = (e.clientY - rect.top) / rect.height;
      zoomTo(zoom + (e.deltaY < 0 ? ZOOM_STEP : -ZOOM_STEP), cx, cy);
    };
    el.addEventListener("wheel", handleWheel, { passive: false });
    return () => {
      el.removeEventListener("wheel", handleWheel);
    };
  }, [zoom, zoomTo]);

  function onMouseDown(e: RMouseEvent) {
    if (zoom <= 0.25) return;
    setDragging(true);
    setDragStart({ x: e.clientX - pan.x, y: e.clientY - pan.y });
  }

  function onMouseMove(e: RMouseEvent) {
    if (!dragging) return;
    updateZoomState((p) => ({
      ...p,
      pan: { x: e.clientX - dragStart.x, y: e.clientY - dragStart.y },
    }));
  }

  function onMouseUp() {
    setDragging(false);
  }

  function onLoad(e: React.SyntheticEvent<HTMLImageElement>) {
    const img = e.currentTarget;
    const dims = { width: img.naturalWidth, height: img.naturalHeight };
    setErroredSrc(null);
    setNaturalDims(dims);
    onMeta?.(dims);
    const rect = containerRef.current?.getBoundingClientRect();
    if (rect && rect.width > 0 && rect.height > 0 && zoom === 1 && pan.x === 0 && pan.y === 0) {
      updateZoomState(computeFitZoom(rect, dims));
    }
  }

  function onError() {
    setErroredSrc(src);
  }

  const [bgMode, setBgMode] = useState<"checkerboard" | "surface">(background);
  const [isPix, setIsPix] = useState<boolean>(pixelated);

  const cursor = dragging ? "grabbing" : "grab";
  const btnCls =
    "text-ink px-2.5 py-1 rounded-full text-xs font-medium min-w-[28px] text-center cursor-pointer bg-surface hover:bg-hairline border border-hairline disabled:opacity-30 disabled:cursor-default transition-colors";

  return (
    <div className="flex flex-col flex-1 min-h-0">
      <div className="flex items-center gap-1.5 py-1.5 px-2 bg-surface-soft border-b border-hairline shrink-0 flex-wrap">
        <button
          type="button"
          aria-label="Zoom out"
          className={btnCls}
          onClick={() => zoomTo(zoom - ZOOM_STEP)}
          disabled={zoom <= MIN_ZOOM}
        >
          −
        </button>
        <span className="font-mono text-xs text-slate min-w-[42px] text-center select-none">
          {Math.round(zoom * 100)}%
        </span>
        <button
          type="button"
          aria-label="Zoom in"
          className={btnCls}
          onClick={() => zoomTo(zoom + ZOOM_STEP)}
          disabled={zoom >= MAX_ZOOM}
        >
          +
        </button>
        <div className="h-4 w-px bg-hairline mx-1" />
        <button
          type="button"
          aria-label="Fit view"
          className={btnCls}
          onClick={() =>
            updateZoomState(computeFitZoom(containerRef.current?.getBoundingClientRect(), naturalDims))
          }
        >
          Fit
        </button>
        <button
          type="button"
          aria-label="Actual size 1:1"
          className={btnCls}
          onClick={() =>
            updateZoomState(computeCenteredZoom(containerRef.current?.getBoundingClientRect(), naturalDims, 1))
          }
        >
          1:1
        </button>
        <div className="h-4 w-px bg-hairline mx-1" />
        <button
          type="button"
          aria-label="Toggle background pattern"
          className={btnCls}
          onClick={() => setBgMode((m) => (m === "checkerboard" ? "surface" : "checkerboard"))}
        >
          {bgMode === "checkerboard" ? "Checker" : "Solid"}
        </button>
        <button
          type="button"
          aria-label="Toggle pixelated rendering"
          className={`${btnCls} ${isPix ? "bg-brand-green-soft text-brand-green-dark border-brand-green-mid" : ""}`}
          onClick={() => setIsPix((p) => !p)}
        >
          Pixel
        </button>
      </div>

      <div
        ref={containerRef}
        className={`flex-1 overflow-hidden relative rounded-b-lg min-h-[240px] select-none ${
          bgMode === "checkerboard" ? "bg-checkerboard" : "bg-surface"
        }`}
        onMouseDown={onMouseDown}
        onMouseMove={onMouseMove}
        onMouseUp={onMouseUp}
        onMouseLeave={onMouseUp}
      >
        {hasError ? (
          <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center text-danger">
            <svg className="w-10 h-10 mb-2 opacity-60" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
            </svg>
            <p className="text-sm font-medium">Image unavailable or missing on disk</p>
            <p className="text-xs text-stone mt-1 font-mono break-all max-w-[280px]">{src}</p>
          </div>
        ) : (
          <img
            src={src}
            alt={alt}
            onLoad={onLoad}
            onError={onError}
            draggable={false}
            className={`absolute top-0 left-0 origin-top-left select-none max-w-none ${isPix ? "pixelated" : ""}`}
            style={{
              transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
              cursor,
            }}
          />
        )}
      </div>
    </div>
  );
}
