import React, { useState, useCallback } from "react";
import { useSearchParams, useNavigate } from "react-router-dom";
import { useSession } from "../../app/session-context";
import { DatasourceType, SeedStrategy, SimilarBatchItem, DiscoveredMemberItem } from "../../shared/api/twin";
import { AssetRef, assetImageUrl } from "../../shared/assets/assetRef";
import { AssetPreviewModal } from "../../shared/preview/AssetPreviewModal";
import BatchDetailModal from "./BatchDetailModal";
import { buildDiscoverJsonExport, buildDiscoverCsvExport, triggerDownload } from "./exportDiscover";
import {
  DISCOVER_BOUNDS,
  DISCOVER_THRESHOLD_PRESETS,
  parseDiscoverSearchParams,
  validateDiscoverForm,
} from "./discoverConfig";

export default function DiscoverPage() {
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();
  const session = useSession();

  const {
    params,
    lastRunParams,
    result,
    clientElapsedMs,
    ranAt,
    loading,
    error,
    aborted,
    setDiscoverParams,
    runDiscover,
    cancelDiscover,
    queueSearchWithAsset,
    openComparePair,
    setCompareReference,
    setCompareCandidate,
  } = session;

  const [initialParams] = useState(() => parseDiscoverSearchParams(searchParams, params));

  // Local form inputs state for controlled editing & validation before submitting
  const [datasource, setDatasource] = useState<DatasourceType>(initialParams.datasource);
  const [maxDiffRatioStr, setMaxDiffRatioStr] = useState<string>(String(initialParams.max_diff_ratio));
  const [maxHammingStr, setMaxHammingStr] = useState<string>(String(initialParams.max_hamming));
  const [maxBatchesStr, setMaxBatchesStr] = useState<string>(String(initialParams.max_batches));
  const [batchSizeStr, setBatchSizeStr] = useState<string>(String(initialParams.batch_size));
  const [maxProbesStr, setMaxProbesStr] = useState<string>(String(initialParams.max_probes));
  const [seedStrategy, setSeedStrategy] = useState<SeedStrategy>(initialParams.seed_strategy);

  // Keep form synced on browser Back/Forward navigation without triggering discovery
  const searchParamsStr = searchParams.toString();
  const [syncedSearchStr, setSyncedSearchStr] = useState<string>(searchParamsStr);
  if (searchParamsStr !== syncedSearchStr) {
    setSyncedSearchStr(searchParamsStr);
    const parsed = parseDiscoverSearchParams(searchParams, params);
    setDatasource(parsed.datasource);
    setMaxDiffRatioStr(String(parsed.max_diff_ratio));
    setMaxHammingStr(String(parsed.max_hamming));
    setMaxBatchesStr(String(parsed.max_batches));
    setBatchSizeStr(String(parsed.batch_size));
    setMaxProbesStr(String(parsed.max_probes));
    setSeedStrategy(parsed.seed_strategy);
  }

  const [showAdvanced, setShowAdvanced] = useState<boolean>(false);
  const [validationError, setValidationError] = useState<string | null>(null);

  // Modals state
  const [previewAsset, setPreviewAsset] = useState<AssetRef | null>(null);
  const [previewExtraMeta, setPreviewExtraMeta] = useState<{ label: string; value: string }[]>([]);
  const [detailBatch, setDetailBatch] = useState<SimilarBatchItem | null>(null);

  const closeDetailModal = useCallback(() => setDetailBatch(null), []);
  const closePreviewModal = useCallback(() => setPreviewAsset(null), []);

  const openPreview = (asset: AssetRef, meta: { label: string; value: string }[] = []) => {
    setPreviewAsset(asset);
    setPreviewExtraMeta(meta);
  };

  // Per-image error tracking
  const [imgErrors, setImgErrors] = useState<Record<string, boolean>>({});

  const handleImageError = (key: string) => {
    setImgErrors((prev) => ({ ...prev, [key]: true }));
  };

  // CRITICAL: NEVER trigger runDiscover automatically in useEffect.

  const handleStartOrRerun = (e: React.FormEvent) => {
    e.preventDefault();
    setValidationError(null);

    const validated = validateDiscoverForm({
      datasource,
      maxDiffRatioStr,
      maxHammingStr,
      maxBatchesStr,
      batchSizeStr,
      maxProbesStr,
      seedStrategy,
    });

    if (!validated.ok) {
      setValidationError(validated.error);
      return;
    }

    const nextParams = validated.params;
    setDiscoverParams(nextParams);
    const nextSearch = {
      datasource: nextParams.datasource,
      max_diff_ratio: String(nextParams.max_diff_ratio),
      max_hamming: String(nextParams.max_hamming),
      max_batches: String(nextParams.max_batches),
      batch_size: String(nextParams.batch_size),
      max_probes: String(nextParams.max_probes),
      seed_strategy: nextParams.seed_strategy,
    };
    setSyncedSearchStr(new URLSearchParams(nextSearch).toString());
    setSearchParams(nextSearch);

    runDiscover(nextParams);
  };

  const buildExportFilename = (exportParams: typeof params, ext: "json" | "csv") => {
    const diffTag = String(exportParams.max_diff_ratio).replace(".", "_");
    return `discover_${exportParams.datasource}_d${diffTag}_h${exportParams.max_hamming}_${Date.now()}.${ext}`;
  };

  const handleExportJson = () => {
    if (!result) return;
    const exportParams = lastRunParams ?? params;
    const jsonStr = buildDiscoverJsonExport(result, exportParams, {
      exportedAt: new Date().toISOString(),
      clientElapsedMs,
    });
    triggerDownload(buildExportFilename(exportParams, "json"), jsonStr, "application/json");
  };

  const handleExportCsv = () => {
    if (!result) return;
    const exportParams = lastRunParams ?? params;
    const csvStr = buildDiscoverCsvExport(result, exportParams, {
      exportedAt: new Date().toISOString(),
    });
    triggerDownload(buildExportFilename(exportParams, "csv"), csvStr, "text/csv;charset=utf-8;");
  };

  const handleCompareWithSeed = (
    seed: DiscoveredMemberItem,
    member: DiscoveredMemberItem,
    ds: DatasourceType
  ) => {
    const seedRef: AssetRef = {
      id: seed.id,
      filename: seed.filename,
      datasource: ds,
      path: seed.path,
    };
    const memberRef: AssetRef = {
      id: member.id,
      filename: member.filename,
      datasource: ds,
      path: member.path,
      metrics: {
        source: "discover",
        seedId: seed.id,
        seedFilename: seed.filename,
        dhashDistance: member.dhash_distance,
        phashDistance: member.phash_distance,
        diffRatio: member.diff_ratio,
        verifierScore: member.verifier_score,
        matchLevel: member.match_level,
      },
    };
    openComparePair(seedRef, memberRef);
  };

  // Check if current form params differ from lastRunParams (without masking "0" or invalid inputs)
  const paramsDiffer = useCallback(() => {
    if (!lastRunParams) return false;
    return (
      lastRunParams.datasource !== datasource ||
      String(lastRunParams.max_diff_ratio) !== maxDiffRatioStr.trim() ||
      String(lastRunParams.max_hamming) !== maxHammingStr.trim() ||
      String(lastRunParams.max_batches) !== maxBatchesStr.trim() ||
      String(lastRunParams.batch_size) !== batchSizeStr.trim() ||
      String(lastRunParams.max_probes) !== maxProbesStr.trim() ||
      lastRunParams.seed_strategy !== seedStrategy
    );
  }, [
    lastRunParams,
    datasource,
    maxDiffRatioStr,
    maxHammingStr,
    maxBatchesStr,
    batchSizeStr,
    maxProbesStr,
    seedStrategy,
  ]);

  return (
    <div className="min-h-screen bg-surface p-6 flex flex-col gap-6 max-w-[1400px] mx-auto">
      {/* Top Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 bg-white p-6 rounded-2xl border border-hairline shadow-xs">
        <div>
          <h1 className="text-xl font-bold text-ink flex flex-wrap items-center gap-2.5">
            <span>探索发现 (Seedless Discovery)</span>
            <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-brand-green/20 text-brand-green-dark whitespace-nowrap">
              无图全库聚类探测
            </span>
          </h1>
          <p className="text-xs text-stone mt-1">
            无需上传种子图，自动在索引库中随机采样代表图（Seed）并多级召回/验证，发现潜在重复或变体分组。
          </p>
        </div>
        <div className="flex items-center gap-3 flex-wrap">
          <button
            type="button"
            onClick={() => navigate("/library")}
            className="px-4 py-2 bg-white border border-hairline rounded-full text-xs font-medium text-slate hover:bg-surface transition-colors cursor-pointer shadow-xs"
          >
            浏览索引库 (/library)
          </button>
          <button
            type="button"
            onClick={() => navigate("/manage")}
            className="px-4 py-2 bg-white border border-hairline rounded-full text-xs font-medium text-slate hover:bg-surface transition-colors cursor-pointer shadow-xs"
          >
            系统管理 (/manage)
          </button>
        </div>
      </div>

      {/* Parameter Form Section */}
      <div className="bg-white p-6 rounded-2xl border border-hairline shadow-xs">
        <form onSubmit={handleStartOrRerun} noValidate className="flex flex-col gap-5">
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 items-end">
            {/* Datasource selector */}
            <div className="flex flex-col gap-1.5">
              <label className="text-xs font-semibold uppercase tracking-wider text-stone">数据源 (Datasource)</label>
              <div className="flex rounded-lg overflow-hidden border border-hairline bg-surface p-0.5">
                <button
                  type="button"
                  className={`flex-1 py-2 text-xs font-semibold rounded-md transition-colors cursor-pointer ${
                    datasource === "skin" ? "bg-white text-ink shadow-xs" : "text-stone hover:text-slate"
                  }`}
                  onClick={() => setDatasource("skin")}
                >
                  Skin (皮肤)
                </button>
                <button
                  type="button"
                  className={`flex-1 py-2 text-xs font-semibold rounded-md transition-colors cursor-pointer ${
                    datasource === "cape" ? "bg-white text-ink shadow-xs" : "text-stone hover:text-slate"
                  }`}
                  onClick={() => setDatasource("cape")}
                >
                  Cape (披风)
                </button>
              </div>
            </div>

            {/* Max Diff Ratio Input */}
            <div className="flex flex-col gap-1.5">
              <label
                htmlFor="discover-max-diff-ratio"
                className="text-xs font-semibold uppercase tracking-wider text-stone flex items-center justify-between gap-2"
              >
                <span>最大差异比 (max_diff_ratio)</span>
                <span className="font-mono text-[11px] text-slate lowercase">
                  {Number.isFinite(Number(maxDiffRatioStr)) && maxDiffRatioStr.trim() !== ""
                    ? `${Math.round(Number(maxDiffRatioStr) * 100)}%`
                    : "0..1"}
                </span>
              </label>
              <input
                id="discover-max-diff-ratio"
                type="number"
                step={DISCOVER_BOUNDS.max_diff_ratio.step}
                min={DISCOVER_BOUNDS.max_diff_ratio.min}
                max={DISCOVER_BOUNDS.max_diff_ratio.max}
                value={maxDiffRatioStr}
                onChange={(e) => setMaxDiffRatioStr(e.target.value)}
                className="bg-surface border border-hairline rounded-lg px-3 py-2 text-xs font-mono text-ink focus:outline-none focus:border-brand-green focus:bg-white"
              />
            </div>

            {/* Max Hamming Distance Input */}
            <div className="flex flex-col gap-1.5">
              <label
                htmlFor="discover-max-hamming"
                className="text-xs font-semibold uppercase tracking-wider text-stone flex items-center justify-between gap-2"
              >
                <span>pHash 召回半径 (max_hamming)</span>
                <span className="font-mono text-[11px] text-slate">0..64 bits</span>
              </label>
              <input
                id="discover-max-hamming"
                type="number"
                min={DISCOVER_BOUNDS.max_hamming.min}
                max={DISCOVER_BOUNDS.max_hamming.max}
                value={maxHammingStr}
                onChange={(e) => setMaxHammingStr(e.target.value)}
                className="bg-surface border border-hairline rounded-lg px-3 py-2 text-xs font-mono text-ink focus:outline-none focus:border-brand-green focus:bg-white"
              />
            </div>

            {/* Primary Action Buttons */}
            <div className="flex items-center gap-2.5">
              <button
                type="submit"
                disabled={loading}
                className="flex-1 py-2.5 px-5 bg-brand-green text-brand-teal-deep rounded-full text-xs font-semibold hover:bg-brand-green-hover transition-colors shadow-sm disabled:opacity-50 cursor-pointer flex items-center justify-center gap-2"
              >
                {loading && (
                  <svg className="animate-spin -ml-1 mr-2 h-4 w-4 text-brand-teal-deep" fill="none" viewBox="0 0 24 24">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                    <path
                      className="opacity-75"
                      fill="currentColor"
                      d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"
                    />
                  </svg>
                )}
                <span>{result ? "重新发现" : "开始发现"}</span>
              </button>

              {loading && (
                <button
                  type="button"
                  onClick={cancelDiscover}
                  className="py-2.5 px-4 bg-danger-soft text-danger border border-danger/30 rounded-full text-xs font-semibold hover:bg-danger/20 transition-colors cursor-pointer shadow-xs"
                >
                  取消等待
                </button>
              )}

              <button
                type="button"
                onClick={() => setShowAdvanced(!showAdvanced)}
                className="py-2.5 px-4 bg-surface text-slate border border-hairline rounded-full text-xs font-medium hover:bg-hairline transition-colors cursor-pointer shadow-xs"
              >
                {showAdvanced ? "收起高级参数" : "高级参数"}
              </button>
            </div>
          </div>

          {/* Threshold Presets & Latency Hint */}
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 pt-1 text-xs">
            <div className="flex items-center gap-2 flex-wrap">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-stone">阈值参考填充:</span>
              {DISCOVER_THRESHOLD_PRESETS.map((preset) => {
                const active =
                  Number(maxDiffRatioStr) === preset.max_diff_ratio &&
                  Number(maxHammingStr) === preset.max_hamming;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => {
                      setMaxDiffRatioStr(String(preset.max_diff_ratio));
                      setMaxHammingStr(String(preset.max_hamming));
                    }}
                    className={`px-3 py-1 rounded-full text-[11px] font-medium border transition-colors cursor-pointer ${
                      active
                        ? "bg-brand-green/20 border-brand-green text-brand-green-dark font-semibold"
                        : "bg-surface border-hairline text-slate hover:bg-hairline/60"
                    }`}
                  >
                    {preset.label}
                  </button>
                );
              })}
            </div>
            <span className="text-[11px] text-stone">
              提示：调高差异比不增加校验量；放大 pHash 半径会倍增候选校验数与耗时。
            </span>
          </div>

          {/* Validation Error Banner */}
          {validationError && (
            <div className="bg-danger-soft border border-danger/30 text-danger px-4 py-2.5 rounded-lg text-xs">
              {validationError}
            </div>
          )}

          {/* Advanced Parameters Collapsible */}
          {showAdvanced && (
            <div className="pt-4 border-t border-hairline grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 bg-surface-soft p-4 rounded-xl">
              <div className="flex flex-col gap-1.5">
                <label htmlFor="discover-max-batches" className="text-[11px] font-semibold uppercase tracking-wider text-stone">
                  最大分组数 (max_batches: {DISCOVER_BOUNDS.max_batches.min}..{DISCOVER_BOUNDS.max_batches.max})
                </label>
                <input
                  id="discover-max-batches"
                  type="number"
                  min={DISCOVER_BOUNDS.max_batches.min}
                  max={DISCOVER_BOUNDS.max_batches.max}
                  value={maxBatchesStr}
                  onChange={(e) => setMaxBatchesStr(e.target.value)}
                  className="bg-white border border-hairline rounded-lg px-3 py-2 text-xs font-mono text-ink focus:outline-none focus:border-brand-green"
                />
              </div>

              <div className="flex flex-col gap-1.5">
                <label htmlFor="discover-batch-size" className="text-[11px] font-semibold uppercase tracking-wider text-stone">
                  每组条目数 (batch_size: {DISCOVER_BOUNDS.batch_size.min}..{DISCOVER_BOUNDS.batch_size.max})
                </label>
                <input
                  id="discover-batch-size"
                  type="number"
                  min={DISCOVER_BOUNDS.batch_size.min}
                  max={DISCOVER_BOUNDS.batch_size.max}
                  value={batchSizeStr}
                  onChange={(e) => setBatchSizeStr(e.target.value)}
                  className="bg-white border border-hairline rounded-lg px-3 py-2 text-xs font-mono text-ink focus:outline-none focus:border-brand-green"
                />
              </div>

              <div className="flex flex-col gap-1.5">
                <label htmlFor="discover-max-probes" className="text-[11px] font-semibold uppercase tracking-wider text-stone">
                  最大探测次数 (max_probes: {DISCOVER_BOUNDS.max_probes.min}..{DISCOVER_BOUNDS.max_probes.max})
                </label>
                <input
                  id="discover-max-probes"
                  type="number"
                  min={DISCOVER_BOUNDS.max_probes.min}
                  max={DISCOVER_BOUNDS.max_probes.max}
                  value={maxProbesStr}
                  onChange={(e) => setMaxProbesStr(e.target.value)}
                  className="bg-white border border-hairline rounded-lg px-3 py-2 text-xs font-mono text-ink focus:outline-none focus:border-brand-green"
                />
              </div>

              <div className="flex flex-col gap-1.5">
                <label htmlFor="discover-seed-strategy" className="text-[11px] font-semibold uppercase tracking-wider text-stone">种子采样策略 (seed_strategy)</label>
                <select
                  id="discover-seed-strategy"
                  value={seedStrategy}
                  onChange={(e) => setSeedStrategy(e.target.value as SeedStrategy)}
                  className="bg-white border border-hairline rounded-lg px-3 py-2 text-xs font-medium text-ink focus:outline-none focus:border-brand-green cursor-pointer"
                >
                  <option value="random">Random (随机采样)</option>
                  <option value="sequential">Sequential (顺序采样)</option>
                </select>
              </div>
            </div>
          )}
        </form>
      </div>

      {/* Status & Honesty Banners */}
      {loading && (
        <div className="bg-brand-green/10 border border-brand-green/30 text-brand-green-dark px-5 py-4 rounded-2xl text-xs flex items-center gap-3 shadow-xs">
          <svg className="animate-spin h-5 w-5 text-brand-green-dark shrink-0" fill="none" viewBox="0 0 24 24">
            <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
            <path
              className="opacity-75"
              fill="currentColor"
              d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"
            />
          </svg>
          <span className="font-medium">正在探测相似分组（服务端计算中，无实时进度百分比）</span>
        </div>
      )}

      {aborted && !loading && (
        <div className="bg-warning-bg border border-warning-text/30 text-warning-text px-5 py-3.5 rounded-2xl text-xs shadow-xs">
          已取消本次等待（服务端可能仍在后台完成计算）
        </div>
      )}

      {error && (
        <div className="bg-danger-soft border border-danger/30 text-danger px-5 py-4 rounded-2xl text-xs flex items-center justify-between gap-4 shadow-xs">
          <div>
            <span className="font-semibold">探测失败：</span> {error}
          </div>
          <button
            type="button"
            onClick={() => runDiscover()}
            className="px-3.5 py-1.5 bg-danger text-white rounded-full text-xs font-semibold hover:opacity-90 transition-opacity cursor-pointer shrink-0"
          >
            重试
          </button>
        </div>
      )}

      {result && paramsDiffer() && !loading && (
        <div className="bg-warning-bg border border-warning-text/30 text-warning-text px-5 py-3.5 rounded-2xl text-xs flex items-center justify-between gap-4 shadow-xs">
          <div>
            <span><strong>上次运行结果</strong>（当前参数已修改，与上次运行快照不一致）。</span>
            {lastRunParams && (
              <div className="text-[11px] text-stone mt-0.5 font-mono">
                上次参数: datasource={lastRunParams.datasource}, max_diff_ratio={lastRunParams.max_diff_ratio}, max_hamming={lastRunParams.max_hamming}, max_batches={lastRunParams.max_batches}, batch_size={lastRunParams.batch_size}, max_probes={lastRunParams.max_probes}
              </div>
            )}
          </div>
          <button
            type="button"
            onClick={handleStartOrRerun}
            className="px-3.5 py-1.5 bg-brand-green text-brand-teal-deep rounded-full text-xs font-semibold hover:bg-brand-green-hover transition-colors cursor-pointer shrink-0"
          >
            以新参数运行
          </button>
        </div>
      )}

      {result === null && !loading && !error && !aborted && (
        <div className="bg-white border border-hairline rounded-2xl p-10 text-center flex flex-col items-center justify-center gap-3 shadow-xs">
          <div className="w-12 h-12 rounded-full bg-surface border border-hairline flex items-center justify-center text-stone">
            <svg className="w-6 h-6" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
            </svg>
          </div>
          <h2 className="text-sm font-semibold text-ink">尚无探索结果</h2>
          <p className="text-xs text-stone max-w-md leading-relaxed">
            Seedless 发现不需要上传任何图片。选择数据源并设定像素差异比与召回半径阈值后点击上方「开始发现」，系统将自动抽样并探测相似图组。
          </p>
        </div>
      )}

      {result && result.count === 0 && !loading && (
        <div className="bg-white border border-hairline rounded-2xl p-8 text-center flex flex-col items-center justify-center gap-3 shadow-xs">
          <div className="text-sm font-medium text-ink">
            本次探测未发现满足条件的分组（共探测 {result.total_probes} 次）
          </div>
          <p className="text-xs text-stone max-w-lg leading-relaxed">
            建议：适当调高 <code className="font-mono bg-surface px-1 py-0.5 rounded text-slate">max_diff_ratio</code> / <code className="font-mono bg-surface px-1 py-0.5 rounded text-slate">max_hamming</code> 阈值、增加 <code className="font-mono bg-surface px-1 py-0.5 rounded text-slate">max_probes</code> 预算，或前往 <a href="/library" onClick={(e) => { e.preventDefault(); navigate("/library"); }} className="text-brand-green-dark underline font-medium">/library</a> 确认索引库是否有足够数据。
          </p>
        </div>
      )}

      {/* Result Presentation */}
      {result && result.count > 0 && (
        <div className="flex flex-col gap-6">
          {/* Summary Bar & Telemetry */}
          <div className="bg-white p-6 rounded-2xl border border-hairline shadow-xs flex flex-col gap-4">
            <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
              <div>
                <h2 className="text-base font-bold text-ink flex items-center gap-2 flex-wrap">
                  <span>发现摘要</span>
                  <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-brand-green/20 text-brand-green-dark font-mono">
                    {result.count} 个分组
                  </span>
                  <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-surface border border-hairline text-slate font-mono">
                    {result.batches.reduce((acc, b) => acc + b.size, 0)} 个返回素材
                  </span>
                </h2>
                <div className="text-xs text-stone mt-1 flex items-center gap-4 flex-wrap">
                  <span>总探测次数: <strong className="font-mono text-slate">{result.total_probes}</strong></span>
                  <span>服务端耗时: <strong className="font-mono text-slate">{result.query_time_ms} ms</strong></span>
                  {clientElapsedMs !== null && (
                    <span>客户端等待: <strong className="font-mono text-slate">{clientElapsedMs.toFixed(1)} ms</strong></span>
                  )}
                  {ranAt && (
                    <span>运行时间: <strong className="font-mono text-slate">{new Date(ranAt).toLocaleTimeString()}</strong></span>
                  )}
                </div>
                {lastRunParams && (
                  <div className="text-[11px] text-stone mt-1 font-mono">
                    运行参数: datasource={lastRunParams.datasource}, max_diff_ratio={lastRunParams.max_diff_ratio}, max_hamming={lastRunParams.max_hamming}, max_batches={lastRunParams.max_batches}, batch_size={lastRunParams.batch_size}, max_probes={lastRunParams.max_probes}, seed_strategy={lastRunParams.seed_strategy}
                  </div>
                )}
              </div>

              {/* Export Buttons */}
              <div className="flex items-center gap-2.5 flex-wrap">
                <button
                  type="button"
                  onClick={handleExportJson}
                  className="px-4 py-2 bg-white border border-hairline rounded-full text-xs font-semibold text-slate hover:bg-surface transition-colors cursor-pointer shadow-xs flex items-center gap-1.5"
                >
                  <svg className="w-4 h-4 text-stone" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
                  </svg>
                  <span>导出 JSON</span>
                </button>
                <button
                  type="button"
                  onClick={handleExportCsv}
                  className="px-4 py-2 bg-white border border-hairline rounded-full text-xs font-semibold text-slate hover:bg-surface transition-colors cursor-pointer shadow-xs flex items-center gap-1.5"
                >
                  <svg className="w-4 h-4 text-stone" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
                  </svg>
                  <span>导出 CSV</span>
                </button>
              </div>
            </div>

            {/* Explicit Notices */}
            <div className="bg-surface rounded-xl p-3.5 border border-hairline text-xs text-stone flex flex-col sm:flex-row gap-4">
              <div className="flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-brand-green shrink-0"></span>
                <span>成员仅与代表图验证相似，不保证成员之间两两相似</span>
              </div>
              <div className="flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-stone shrink-0"></span>
                <span>结果为当前探测预算内发现，非全库查重完成</span>
              </div>
            </div>

            {/* Stage Telemetry Grid */}
            {result.stages && (
              <div className="grid grid-cols-1 md:grid-cols-3 gap-3 pt-2">
                <div className="bg-surface rounded-xl p-3 border border-hairline">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-stone mb-1">召回阶段 (Recall)</div>
                  <div className="text-xs font-mono text-ink flex flex-col gap-0.5">
                    <div>评估探测: {result.stages.recall.probes_evaluated}</div>
                    <div>召回候选: {result.stages.recall.candidates_recalled}</div>
                    <div>耗时: {result.stages.recall.elapsed_ms} ms</div>
                  </div>
                </div>
                <div className="bg-surface rounded-xl p-3 border border-hairline">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-stone mb-1">I/O 加载 (IO Load)</div>
                  <div className="text-xs font-mono text-ink flex flex-col gap-0.5">
                    <div>加载图片: {result.stages.io_load.images_loaded}</div>
                    <div>耗时: {result.stages.io_load.elapsed_ms} ms</div>
                  </div>
                </div>
                <div className="bg-surface rounded-xl p-3 border border-hairline">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-stone mb-1">验证阶段 (Verify)</div>
                  <div className="text-xs font-mono text-ink flex flex-col gap-0.5">
                    <div>验证器: {result.stages.verify.verifier}</div>
                    <div>验证配对: {result.stages.verify.pairs_verified} (成型 {result.stages.verify.batches_formed})</div>
                    <div>耗时: {result.stages.verify.elapsed_ms} ms</div>
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Batch Grid / Cards */}
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
            {result.batches.map((batch) => {
              const seedAssetRef: AssetRef = {
                id: batch.seed.id,
                filename: batch.seed.filename,
                datasource: batch.datasource,
                path: batch.seed.path,
              };
              const seedImgKey = `batch-seed-${batch.batch_id}-${batch.seed.id}`;

              return (
                <div key={batch.batch_id} className="bg-white rounded-2xl border border-hairline p-6 shadow-xs flex flex-col gap-5">
                  {/* Batch Header */}
                  <div className="flex items-center justify-between border-b border-hairline pb-4">
                    <div className="flex items-center gap-2.5">
                      <span className="px-2.5 py-1 rounded-lg bg-surface text-ink font-mono text-xs font-bold border border-hairline">
                        #{batch.batch_id}
                      </span>
                      <div>
                        <div className="text-sm font-bold text-ink">相似分组</div>
                        <div className="text-xs text-stone font-mono">
                          包含 <strong className="text-slate font-medium">{batch.size}</strong> 个成员 · 最大差异比: <strong className="text-slate font-mono">{batch.max_diff_ratio}</strong>
                        </div>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => setDetailBatch(batch)}
                      className="px-3.5 py-1.5 bg-brand-green/20 border border-brand-green/40 rounded-full text-xs font-semibold text-brand-green-dark hover:bg-brand-green/30 transition-colors cursor-pointer shadow-xs"
                    >
                      组详情 ({batch.size})
                    </button>
                  </div>

                  {/* Seed + Thumbnails Showcase */}
                  <div className="flex flex-col sm:flex-row gap-4 items-start sm:items-center bg-surface p-3.5 rounded-xl border border-hairline">
                    {/* Seed Thumbnail */}
                    <div className="flex flex-col items-center gap-1.5 shrink-0">
                      <div className="w-20 h-20 bg-white rounded-lg overflow-hidden border border-hairline flex items-center justify-center bg-checkerboard relative group shadow-xs">
                        {imgErrors[seedImgKey] ? (
                          <div className="text-[9px] text-stone text-center">X</div>
                        ) : (
                          <img
                            src={assetImageUrl({ filename: batch.seed.filename, datasource: batch.datasource, id: batch.seed.id })}
                            alt={batch.seed.filename}
                            className="w-full h-full object-cover pixelated"
                            onError={() => handleImageError(seedImgKey)}
                          />
                        )}
                        <span className="absolute top-1 left-1 px-1.5 py-0.2 bg-brand-teal-deep/80 text-white text-[9px] font-semibold rounded">
                          Seed
                        </span>
                      </div>
                      <span className="text-[10px] font-mono text-stone truncate max-w-[80px]" title={batch.seed.filename}>
                        {batch.seed.filename}
                      </span>
                      <div className="flex items-center gap-1">
                        <button
                          type="button"
                          className="px-2 py-0.5 bg-white border border-hairline rounded-full text-[10px] text-slate hover:bg-surface cursor-pointer"
                          onClick={() => openPreview(seedAssetRef, [{ label: "Role", value: "Seed (代表图)" }])}
                        >
                          预览
                        </button>
                        <button
                          type="button"
                          className="px-2 py-0.5 bg-brand-green/20 border border-brand-green/40 rounded-full text-[10px] font-semibold text-brand-green-dark hover:bg-brand-green/35 cursor-pointer"
                          onClick={() => {
                            queueSearchWithAsset(seedAssetRef);
                            navigate("/search");
                          }}
                        >
                          以此搜索
                        </button>
                      </div>
                    </div>

                    {/* Member Thumbnails Strip */}
                    <div className="flex-1 min-w-0 flex flex-col gap-1.5">
                      <div className="text-xs font-medium text-stone">成员缩略图预览 ({batch.members.length})</div>
                      <div className="flex items-center gap-2 overflow-x-auto pb-1">
                        {batch.members.map((member, mIdx) => {
                          const mImgKey = `batch-member-${batch.batch_id}-${member.id}-${mIdx}`;

                          return (
                            <div key={mImgKey} className="flex flex-col items-center gap-1 shrink-0">
                              <button
                                type="button"
                                aria-label={`查看 ${member.filename} 所属分组详情`}
                                className="w-14 h-14 bg-white rounded-md overflow-hidden border border-hairline flex items-center justify-center bg-checkerboard cursor-pointer hover:border-brand-green transition-colors shadow-xs p-0"
                                title={`${member.filename}\nDiff: ${member.diff_ratio ?? "—"}`}
                                onClick={() => setDetailBatch(batch)}
                              >
                                {imgErrors[mImgKey] ? (
                                  <div className="text-[8px] text-stone text-center">X</div>
                                ) : (
                                  <img
                                    src={assetImageUrl({ filename: member.filename, datasource: batch.datasource, id: member.id })}
                                    alt={member.filename}
                                    className="w-full h-full object-cover pixelated"
                                    onError={() => handleImageError(mImgKey)}
                                  />
                                )}
                              </button>
                              <span className="text-[9px] font-mono text-stone truncate max-w-[56px]" title={member.filename}>
                                {member.filename}
                              </span>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  </div>

                  {/* Members Cards / Quick List */}
                  <div className="flex flex-col gap-2.5">
                    <div className="text-xs font-semibold uppercase tracking-wider text-stone">核心成员指标快照</div>
                    <div className="flex flex-col gap-2 max-h-[260px] overflow-y-auto pr-1">
                      {batch.members.map((member, mIdx) => {
                        const mAssetRef: AssetRef = {
                          id: member.id,
                          filename: member.filename,
                          datasource: batch.datasource,
                          path: member.path,
                        };
                        const mImgKey = `batch-member-card-${batch.batch_id}-${member.id}-${mIdx}`;

                        return (
                          <div
                            key={mImgKey}
                            className="bg-surface-soft p-3 rounded-xl border border-hairline flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs"
                          >
                            <div className="flex items-center gap-3 min-w-0">
                              <div className="w-10 h-10 bg-white rounded-md overflow-hidden border border-hairline shrink-0 bg-checkerboard">
                                {imgErrors[mImgKey] ? (
                                  <div className="text-[8px] text-stone text-center">X</div>
                                ) : (
                                  <img
                                    src={assetImageUrl({ filename: member.filename, datasource: batch.datasource, id: member.id })}
                                    alt={member.filename}
                                    className="w-full h-full object-cover pixelated"
                                    onError={() => handleImageError(mImgKey)}
                                  />
                                )}
                              </div>
                              <div className="min-w-0">
                                <div className="font-medium text-ink truncate" title={member.filename}>
                                  {member.filename}
                                </div>
                                <div className="text-[11px] text-stone font-mono flex items-center gap-2 mt-0.5 flex-wrap">
                                  <span>pHash: <strong className="text-slate font-mono">{member.phash_distance ?? "—"}</strong></span>
                                  <span>差异比: <strong className="text-slate font-mono">{member.diff_ratio !== undefined ? member.diff_ratio : "—"}</strong></span>
                                  <span>验证分: <strong className="text-slate font-mono">{member.verifier_score !== undefined ? member.verifier_score : "—"}</strong></span>
                                </div>
                              </div>
                            </div>

                            <div className="flex items-center gap-1.5 shrink-0 flex-wrap">
                              <button
                                type="button"
                                className="px-2.5 py-1 bg-white border border-hairline rounded-full text-[11px] font-medium text-slate hover:bg-surface transition-colors cursor-pointer"
                                onClick={() => handleCompareWithSeed(batch.seed, member, batch.datasource)}
                              >
                                对比首对
                              </button>
                              <button
                                type="button"
                                className="px-2.5 py-1 bg-white border border-hairline rounded-full text-[11px] font-medium text-slate hover:bg-surface transition-colors cursor-pointer"
                                onClick={() =>
                                  openPreview(mAssetRef, [
                                    { label: "Role", value: "Member (成员)" },
                                    { label: "Seed", value: batch.seed.filename },
                                    { label: "pHash Distance", value: String(member.phash_distance ?? "—") },
                                    { label: "Diff Ratio", value: member.diff_ratio !== undefined ? String(member.diff_ratio) : "—" },
                                    { label: "Verifier Score", value: member.verifier_score !== undefined ? String(member.verifier_score) : "—" },
                                  ])
                                }
                              >
                                预览成员
                              </button>
                              <button
                                type="button"
                                className="px-2.5 py-1 bg-brand-green/20 border border-brand-green/40 rounded-full text-[11px] font-semibold text-brand-green-dark hover:bg-brand-green/35 transition-colors cursor-pointer"
                                onClick={() => {
                                  queueSearchWithAsset(mAssetRef);
                                  navigate("/search");
                                }}
                              >
                                以此图搜索
                              </button>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Modals */}
      <BatchDetailModal
        batch={detailBatch}
        onClose={closeDetailModal}
        onPreviewAsset={(asset, meta) => openPreview(asset, meta ?? [])}
        onCompareWithSeed={(seed, member) => {
          const ds = detailBatch?.datasource ?? lastRunParams?.datasource ?? params.datasource;
          setDetailBatch(null);
          handleCompareWithSeed(seed, member, ds);
        }}
        onSearchWithAsset={(asset) => {
          setDetailBatch(null);
          queueSearchWithAsset(asset);
          navigate("/search");
        }}
      />

      <AssetPreviewModal
        asset={previewAsset}
        extraMeta={previewExtraMeta}
        onClose={closePreviewModal}
        onAddToCompare={(asset, slot) => {
          if (slot === "reference") {
            setCompareReference(asset);
          } else {
            setCompareCandidate(asset);
          }
        }}
        onSearchWithAsset={(asset) => {
          setPreviewAsset(null);
          queueSearchWithAsset(asset);
          navigate("/search");
        }}
      />
    </div>
  );
}
