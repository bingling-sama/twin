import React, { useEffect, useRef, useState } from "react";
import { SimilarBatchItem, DiscoveredMemberItem } from "../../shared/api/twin";
import { AssetRef, assetImageUrl } from "../../shared/assets/assetRef";

export interface BatchDetailModalProps {
  batch: SimilarBatchItem | null;
  onClose: () => void;
  onPreviewAsset: (asset: AssetRef, extraMeta?: { label: string; value: string }[]) => void;
  onCompareWithSeed: (seed: DiscoveredMemberItem, member: DiscoveredMemberItem) => void;
  onSearchWithAsset: (asset: AssetRef) => void;
}

export default function BatchDetailModal({
  batch,
  onClose,
  onPreviewAsset,
  onCompareWithSeed,
  onSearchWithAsset,
}: BatchDetailModalProps) {
  const modalRef = useRef<HTMLDivElement>(null);
  const previouslyFocusedRef = useRef<HTMLElement | null>(null);
  const [imgErrors, setImgErrors] = useState<Record<string, boolean>>({});

  useEffect(() => {
    if (!batch) return;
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
  }, [batch, onClose]);

  if (!batch) return null;

  const handleImageError = (key: string) => {
    setImgErrors((prev) => ({ ...prev, [key]: true }));
  };

  const seedAssetRef: AssetRef = {
    id: batch.seed.id,
    filename: batch.seed.filename,
    datasource: batch.datasource,
    path: batch.seed.path,
    dhashHex: undefined,
    phashHex: undefined,
  };

  return (
    <div
      className="fixed inset-0 bg-brand-teal-deep/60 backdrop-blur-xs flex items-center justify-center z-50 p-4"
      onClick={onClose}
    >
      <div
        ref={modalRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="batch-detail-title"
        className="bg-white rounded-xl w-[min(96vw,1000px)] max-h-[92vh] flex flex-col shadow-2xl overflow-hidden border border-hairline"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex justify-between items-center px-6 py-4 border-b border-hairline bg-surface-soft">
          <div>
            <div className="flex items-center gap-2">
              <h2 id="batch-detail-title" className="text-base font-semibold text-ink">
                相似分组详情 #{batch.batch_id}
              </h2>
              <span className="px-2 py-0.5 rounded-full text-[11px] font-semibold bg-brand-green/20 text-brand-green-dark uppercase">
                {batch.datasource}
              </span>
              <span className="px-2 py-0.5 rounded-full text-[11px] font-medium bg-surface text-slate uppercase border border-hairline">
                {batch.mode}
              </span>
            </div>
            <p className="text-xs text-stone mt-0.5">
              分组包含 <strong className="text-slate font-medium">{batch.size}</strong> 个成员（最大差异比: <strong className="font-mono text-slate">{batch.max_diff_ratio.toFixed(3)}</strong>）
            </p>
          </div>
          <button
            type="button"
            aria-label="关闭弹窗"
            className="text-2xl text-steel hover:bg-hairline px-2.5 py-1 rounded-lg cursor-pointer transition-colors leading-none"
            onClick={onClose}
          >
            ×
          </button>
        </div>

        {/* Content Body */}
        <div className="flex-1 overflow-y-auto p-6 flex flex-col gap-6">
          {/* Notice Banner */}
          <div className="bg-warning-bg border border-warning-text/30 text-warning-text px-4 py-3 rounded-lg text-xs leading-relaxed flex items-start gap-2.5">
            <svg className="w-4 h-4 shrink-0 mt-0.5 text-warning-text" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
            </svg>
            <span><strong>注意：</strong>仅与代表图（Seed）验证相似，不保证成员之间两两相似。</span>
          </div>

          {/* Seed Card Section */}
          <div className="bg-surface rounded-xl p-4 border border-hairline shadow-xs">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-stone mb-3 flex items-center justify-between">
              <span>代表图 (Seed)</span>
              <span className="text-[11px] font-mono text-slate bg-white px-2 py-0.5 rounded border border-hairline">ID: {batch.seed.id}</span>
            </h3>
            <div className="flex flex-col sm:flex-row items-start sm:items-center gap-4 bg-white p-3 rounded-lg border border-hairline">
              <div className="w-24 h-24 shrink-0 bg-surface rounded-lg overflow-hidden border border-hairline flex items-center justify-center bg-checkerboard">
                {imgErrors[`seed-${batch.seed.id}`] ? (
                  <div className="text-[10px] text-stone text-center p-1">加载失败</div>
                ) : (
                  <img
                    src={assetImageUrl({ filename: batch.seed.filename, datasource: batch.datasource, id: batch.seed.id })}
                    alt={batch.seed.filename}
                    className="w-full h-full object-cover pixelated"
                    onError={() => handleImageError(`seed-${batch.seed.id}`)}
                  />
                )}
              </div>
              <div className="flex-1 min-w-0">
                <div className="text-sm font-medium text-ink truncate" title={batch.seed.filename}>
                  {batch.seed.filename}
                </div>
                <div className="text-xs text-stone font-mono mt-1 truncate" title={batch.seed.path}>
                  {batch.seed.path || "—"}
                </div>
                <div className="flex items-center gap-3 mt-3 flex-wrap">
                  <button
                    type="button"
                    className="px-3 py-1.5 bg-white border border-hairline rounded-lg text-xs font-medium text-slate hover:bg-surface transition-colors cursor-pointer shadow-xs"
                    onClick={() =>
                      onPreviewAsset(seedAssetRef, [
                        { label: "Role", value: "Seed (代表图)" },
                        { label: "Path", value: batch.seed.path || "—" },
                      ])
                    }
                  >
                    预览
                  </button>
                  <button
                    type="button"
                    className="px-3 py-1.5 bg-brand-green text-brand-teal-deep rounded-lg text-xs font-semibold hover:bg-brand-green-hover transition-colors cursor-pointer shadow-xs"
                    onClick={() => onSearchWithAsset(seedAssetRef)}
                  >
                    以代表图搜索
                  </button>
                </div>
              </div>
            </div>
          </div>

          {/* Members Table / Cards Section */}
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-stone mb-3">
              成员列表 ({batch.members.length})
            </h3>
            <div className="border border-hairline rounded-xl overflow-hidden bg-white shadow-xs">
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="bg-surface-soft border-b border-hairline text-stone uppercase tracking-wider font-semibold">
                      <th className="py-3 px-4">成员图</th>
                      <th className="py-3 px-4">文件名 / 路径</th>
                      <th className="py-3 px-4">匹配等级</th>
                      <th className="py-3 px-4">pHash 距</th>
                      <th className="py-3 px-4">dHash 距</th>
                      <th className="py-3 px-4">差异比</th>
                      <th className="py-3 px-4">验证分</th>
                      <th className="py-3 px-4 text-right">操作</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-hairline">
                    {batch.members.map((member, idx) => {
                      const memberAssetRef: AssetRef = {
                        id: member.id,
                        filename: member.filename,
                        datasource: batch.datasource,
                        path: member.path,
                      };
                      const imgKey = `member-${member.id}-${idx}`;

                      return (
                        <tr key={imgKey} className="hover:bg-surface-soft/60 transition-colors">
                          <td className="py-3 px-4">
                            <div className="w-12 h-12 bg-surface rounded-md overflow-hidden border border-hairline flex items-center justify-center bg-checkerboard shrink-0">
                              {imgErrors[imgKey] ? (
                                <div className="text-[9px] text-stone text-center">X</div>
                              ) : (
                                <img
                                  src={assetImageUrl({ filename: member.filename, datasource: batch.datasource, id: member.id })}
                                  alt={member.filename}
                                  className="w-full h-full object-cover pixelated"
                                  onError={() => handleImageError(imgKey)}
                                />
                              )}
                            </div>
                          </td>
                          <td className="py-3 px-4">
                            <div className="font-medium text-ink truncate max-w-[200px]" title={member.filename}>
                              {member.filename}
                            </div>
                            <div className="text-[11px] text-stone font-mono truncate max-w-[200px]" title={member.path}>
                              {member.path || `ID: ${member.id}`}
                            </div>
                          </td>
                          <td className="py-3 px-4">
                            <span
                              className={`px-2 py-0.5 rounded text-[11px] font-semibold uppercase ${
                                member.match_level === "confirmed"
                                  ? "bg-brand-green/20 text-brand-green-dark"
                                  : "bg-surface text-slate border border-hairline"
                              }`}
                            >
                              {member.match_level ?? "—"}
                            </span>
                          </td>
                          <td className="py-3 px-4 font-mono text-slate">
                            {member.phash_distance !== undefined && member.phash_distance !== null ? member.phash_distance : "—"}
                          </td>
                          <td className="py-3 px-4 font-mono text-slate">
                            {member.dhash_distance !== undefined && member.dhash_distance !== null ? member.dhash_distance : "—"}
                          </td>
                          <td className="py-3 px-4 font-mono text-slate">
                            {member.diff_ratio !== undefined && member.diff_ratio !== null ? member.diff_ratio.toFixed(3) : "—"}
                          </td>
                          <td className="py-3 px-4 font-mono text-slate">
                            {member.verifier_score !== undefined && member.verifier_score !== null ? member.verifier_score.toFixed(3) : "—"}
                          </td>
                          <td className="py-3 px-4 text-right">
                            <div className="flex items-center justify-end gap-1.5 flex-wrap">
                              <button
                                type="button"
                                className="px-2.5 py-1 bg-surface border border-hairline rounded text-[11px] font-medium text-slate hover:bg-hairline transition-colors cursor-pointer"
                                onClick={() => onCompareWithSeed(batch.seed, member)}
                              >
                                对比
                              </button>
                              <button
                                type="button"
                                className="px-2.5 py-1 bg-surface border border-hairline rounded text-[11px] font-medium text-slate hover:bg-hairline transition-colors cursor-pointer"
                                onClick={() =>
                                  onPreviewAsset(memberAssetRef, [
                                    { label: "Match Level", value: member.match_level || "—" },
                                    { label: "pHash Distance", value: String(member.phash_distance ?? "—") },
                                    { label: "dHash Distance", value: String(member.dhash_distance ?? "—") },
                                    { label: "Diff Ratio", value: member.diff_ratio !== undefined ? member.diff_ratio.toFixed(4) : "—" },
                                    { label: "Verifier Score", value: member.verifier_score !== undefined ? member.verifier_score.toFixed(4) : "—" },
                                  ])
                                }
                              >
                                预览
                              </button>
                              <button
                                type="button"
                                className="px-2.5 py-1 bg-brand-green/20 border border-brand-green/40 rounded text-[11px] font-semibold text-brand-green-dark hover:bg-brand-green/30 transition-colors cursor-pointer"
                                onClick={() => onSearchWithAsset(memberAssetRef)}
                              >
                                搜索
                              </button>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between px-6 py-4 border-t border-hairline bg-surface-soft">
          <span className="text-xs text-stone">
            分组 ID: <strong className="font-mono text-slate">{batch.batch_id}</strong>
          </span>
          <button
            type="button"
            className="px-4 py-2 bg-surface text-slate border border-hairline rounded-lg text-xs font-medium hover:bg-hairline transition-colors cursor-pointer"
            onClick={onClose}
          >
            关闭
          </button>
        </div>
      </div>
    </div>
  );
}
