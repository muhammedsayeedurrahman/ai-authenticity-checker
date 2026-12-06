import React from 'react';
import { getRiskColorRaw, getRiskBg, getRiskBorder, normalizeScore } from '../utils/risk';

/**
 * Compact risk-percentage pill used in list/table rows.
 */
export default function RiskBadge({ score }) {
  const pct = normalizeScore(score);
  const color = getRiskColorRaw(pct);
  const bg = getRiskBg(pct);
  const border = getRiskBorder(pct);

  return (
    <span
      className="inline-flex items-center justify-center px-2.5 py-0.5 rounded-full font-mono text-[11.5px] font-bold tabular-nums"
      style={{
        color,
        backgroundColor: bg,
        border: `1px solid ${border}`,
      }}
    >
      {pct.toFixed(1)}%
    </span>
  );
}
