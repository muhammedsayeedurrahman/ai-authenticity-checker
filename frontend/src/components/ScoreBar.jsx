import React from 'react';
import { motion } from 'framer-motion';
import { getRiskColorRaw, getRiskBg, normalizeScore } from '../utils/risk';

export default function ScoreBar({ name, score }) {
  const percentage = normalizeScore(score);
  const color = getRiskColorRaw(percentage);
  const bg = getRiskBg(percentage);
  const clamped = Math.min(100, Math.max(0, percentage));

  return (
    <div className="mb-3 last:mb-0">
      <div className="flex justify-between items-center mb-1 gap-2">
        <span className="text-xs font-medium text-text-2 truncate">{name}</span>
        <span
          className="text-[11px] font-mono font-semibold px-1.5 py-0.5 rounded tabular-nums"
          style={{ color, backgroundColor: bg }}
        >
          {percentage.toFixed(1)}%
        </span>
      </div>
      <div className="h-2 w-full rounded-full overflow-hidden bg-bg-inset border border-border-dim">
        <motion.div
          initial={{ width: 0 }}
          animate={{ width: `${clamped}%` }}
          transition={{ duration: 0.65, ease: [0.22, 1, 0.36, 1] }}
          className="h-full rounded-full"
          style={{ background: color }}
        />
      </div>
    </div>
  );
}
