import React from 'react';
import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip } from 'recharts';
import { PieChart as PieChartIcon } from 'lucide-react';
import AnimatedNumber from './AnimatedNumber';

const TIER_COLORS = { clear: '#4F9A78', caution: '#D19A4A', critical: '#C95A6B' };
const TIER_LABELS = { clear: 'Low-risk', caution: 'Inconclusive', critical: 'Flagged' };

function ChartTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const { name, value, tier } = payload[0].payload;
  const color = TIER_COLORS[tier];
  return (
    <div className="bg-bg-card px-3 py-2 rounded-md border border-border-mid shadow-card-hover text-xs">
      <p className="font-mono font-semibold flex items-center gap-1.5" style={{ color }}>
        <span className="w-2 h-2 rounded-full" style={{ backgroundColor: color }} />
        {value} {name}
      </p>
    </div>
  );
}

export default function RiskDistributionChart({ counts, total, sampleSize = null }) {
  const displayTotal = sampleSize ?? total;
  const data = ['clear', 'caution', 'critical']
    .map((tier) => ({ tier, name: TIER_LABELS[tier], value: counts[tier] || 0 }))
    .filter((d) => d.value > 0);

  return (
    <div className="card h-full flex flex-col">
      <div className="flex items-center gap-2 mb-4">
        <PieChartIcon size={15} className="text-accent" />
        <div>
          <span className="label-tag block leading-none">Risk Distribution</span>
          <span className="text-[11px] text-text-3">
            {sampleSize ? `Sampled records (n=${sampleSize})` : 'Score tier breakdown'}
          </span>
        </div>
      </div>

      {displayTotal === 0 ? (
        <div className="flex-1 flex items-center justify-center text-center text-text-3 text-xs bg-bg-inset rounded-lg border border-dashed border-border-mid">
          No records available
        </div>
      ) : (
        <>
          <div className="relative h-[150px]">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={data}
                  dataKey="value"
                  nameKey="name"
                  innerRadius="66%"
                  outerRadius="88%"
                  paddingAngle={2}
                  cornerRadius={3}
                  animationDuration={700}
                  animationEasing="ease-out"
                >
                  {data.map((d) => (
                    <Cell key={d.tier} fill={TIER_COLORS[d.tier]} stroke="none" />
                  ))}
                </Pie>
                <Tooltip content={<ChartTooltip />} />
              </PieChart>
            </ResponsiveContainer>

            <div className="absolute inset-0 flex flex-col items-center justify-center pointer-events-none">
              <span className="font-mono text-xl font-semibold text-text-1 leading-none">
                <AnimatedNumber value={displayTotal} />
              </span>
              <span className="text-[11px] font-medium uppercase tracking-wider text-text-3 mt-1">
                Sampled
              </span>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-1.5 mt-3 pt-3 border-t border-border-dim">
            {['clear', 'caution', 'critical'].map((tier) => (
              <div
                key={tier}
                className="flex flex-col items-center py-1.5 px-1 rounded-md bg-bg-inset border border-border-dim"
              >
                <span className="flex items-center gap-1 text-[11px] font-medium text-text-3">
                  <span className="w-1.5 h-1.5 rounded-full" style={{ background: TIER_COLORS[tier] }} />
                  {TIER_LABELS[tier]}
                </span>
                <span className="font-mono text-xs font-semibold text-text-1 mt-0.5 tabular-nums">
                  {counts[tier] || 0}
                </span>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
