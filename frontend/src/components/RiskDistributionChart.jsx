import React from 'react';
import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip } from 'recharts';
import { PieChart as PieChartIcon } from 'lucide-react';
import AnimatedNumber from './AnimatedNumber';

const TIER_COLORS = { clear: '#5FA382', caution: '#D89A7B', critical: '#D45B54' };
const TIER_LABELS = { clear: 'Low Risk', caution: 'Medium Risk', critical: 'High Risk' };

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
      <p className="text-[10px] text-text-3 mt-0.5">Click to filter investigations</p>
    </div>
  );
}

export default function RiskDistributionChart({
  counts,
  total,
  sampleSize = null,
  activeTier = 'all',
  onSelectTier,
}) {
  const displayTotal = sampleSize ?? total;
  const data = ['clear', 'caution', 'critical']
    .map((tier) => ({ tier, name: TIER_LABELS[tier], value: counts[tier] || 0 }))
    .filter((d) => d.value > 0);

  const handleToggle = (tier) => {
    if (!onSelectTier) return;
    onSelectTier(activeTier === tier ? 'all' : tier);
  };

  return (
    <div className="card h-full flex flex-col">
      <div className="flex items-center justify-between gap-2 mb-4">
        <div className="flex items-center gap-2">
          <PieChartIcon size={15} className="text-accent" />
          <div>
            <span className="label-tag block leading-none">Risk Distribution</span>
            <span className="text-[11px] text-text-3">
              {sampleSize ? `Sampled records (n=${sampleSize})` : 'Score tier breakdown'}
            </span>
          </div>
        </div>
        {activeTier !== 'all' && onSelectTier && (
          <button
            type="button"
            onClick={() => onSelectTier('all')}
            className="text-[10px] font-mono text-accent hover:underline"
          >
            Reset
          </button>
        )}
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
                  animationDuration={600}
                  animationEasing="ease-out"
                  onClick={(entry) => entry?.tier && handleToggle(entry.tier)}
                  style={{ cursor: onSelectTier ? 'pointer' : 'default' }}
                >
                  {data.map((d) => (
                    <Cell
                      key={d.tier}
                      fill={TIER_COLORS[d.tier]}
                      fillOpacity={activeTier === 'all' || activeTier === d.tier ? 1 : 0.35}
                      stroke="none"
                    />
                  ))}
                </Pie>
                <Tooltip content={<ChartTooltip />} />
              </PieChart>
            </ResponsiveContainer>

            <div className="absolute inset-0 flex flex-col items-center justify-center pointer-events-none">
              <span className="font-mono text-xl font-semibold text-text-1 leading-none">
                <AnimatedNumber value={displayTotal} />
              </span>
              <span className="text-xs font-medium text-text-3 mt-1">
                Sampled
              </span>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-1.5 mt-3 pt-3 border-t border-border-dim">
            {['clear', 'caution', 'critical'].map((tier) => {
              const isSelected = activeTier === tier;
              return (
                <button
                  key={tier}
                  type="button"
                  onClick={() => handleToggle(tier)}
                  aria-pressed={isSelected}
                  className={`flex flex-col items-center py-1.5 px-1 rounded-md border transition-colors ${
                    isSelected
                      ? 'bg-accent-dim border-accent/60'
                      : 'bg-bg-inset border-border-dim hover:border-border-mid'
                  }`}
                >
                  <span className="flex items-center gap-1 text-[10.5px] font-medium text-text-3">
                    <span className="w-1.5 h-1.5 rounded-full" style={{ background: TIER_COLORS[tier] }} />
                    {TIER_LABELS[tier].replace(' Risk', '')}
                  </span>
                  <span className="font-mono text-xs font-semibold text-text-1 mt-0.5 tabular-nums">
                    {counts[tier] || 0}
                  </span>
                </button>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
}
