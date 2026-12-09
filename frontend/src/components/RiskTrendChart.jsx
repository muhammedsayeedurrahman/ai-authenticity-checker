import React from 'react';
import {
  AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
} from 'recharts';
import { TrendingUp } from 'lucide-react';
import { normalizeScore, getRiskColorRaw } from '../utils/risk';
import { formatShortDateTime } from '../utils/format';

const AXIS_TICK = { fill: 'var(--text-3)', fontSize: 11, fontFamily: 'IBM Plex Mono, monospace' };

function ChartTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const { risk, time, file } = payload[0].payload;
  const color = getRiskColorRaw(risk);

  return (
    <div className="bg-bg-card px-3 py-2 rounded-md border border-border-mid shadow-card-hover text-xs">
      <p className="text-[11px] text-text-3 font-mono mb-0.5">{time}</p>
      {file && <p className="text-xs font-medium text-text-1 truncate max-w-[180px] mb-1">{file}</p>}
      <p className="font-mono font-semibold flex items-center gap-1.5" style={{ color }}>
        <span className="w-2 h-2 rounded-full" style={{ backgroundColor: color }} />
        {risk.toFixed(1)}% risk score
      </p>
      <p className="text-[10px] text-text-3 mt-0.5">Click point to inspect case</p>
    </div>
  );
}

export default function RiskTrendChart({ history = [], onSelectCase }) {
  const data = [...history]
    .reverse()
    .map((item) => ({
      id: item.id,
      raw: item,
      time: formatShortDateTime(item.created_at || item.timestamp),
      file: item.file_name || item.media_type,
      risk: normalizeScore(item.risk_score),
    }));

  const latestRisk = data.length > 0 ? data[data.length - 1].risk : null;

  return (
    <div className="card h-full flex flex-col">
      <div className="flex items-center justify-between gap-2 mb-4">
        <div className="flex items-center gap-2">
          <TrendingUp size={15} className="text-accent" />
          <div>
            <span className="label-tag block leading-none">Risk Score Trend</span>
            <span className="text-[11px] text-text-3">Chronological sample (n={data.length})</span>
          </div>
        </div>
        {latestRisk !== null && (
          <span className="text-[11px] font-mono font-medium px-2 py-0.5 rounded bg-bg-inset text-text-2 border border-border-dim">
            Latest: {latestRisk.toFixed(1)}%
          </span>
        )}
      </div>

      {data.length < 2 ? (
        <div className="h-[190px] flex flex-col items-center justify-center text-center text-text-3 text-xs bg-bg-inset rounded-lg border border-dashed border-border-mid">
          <p className="font-medium text-text-2">Insufficient records for trend</p>
          <p className="mt-0.5">Complete at least 2 analyses to chart score progression.</p>
        </div>
      ) : (
        <div className="h-[195px]">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart
              data={data}
              margin={{ top: 6, right: 8, left: -14, bottom: 0 }}
              onClick={(state) => {
                const payload = state?.activePayload?.[0]?.payload;
                if (payload?.raw && onSelectCase) {
                  onSelectCase(payload.raw);
                }
              }}
              style={{ cursor: onSelectCase ? 'pointer' : 'default' }}
            >
              <defs>
                <linearGradient id="riskTrendFill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#D89A7B" stopOpacity={0.24} />
                  <stop offset="100%" stopColor="#D89A7B" stopOpacity={0.0} />
                </linearGradient>
              </defs>
              <CartesianGrid stroke="var(--border-dim)" strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="time" tick={AXIS_TICK} axisLine={false} tickLine={false} minTickGap={28} />
              <YAxis domain={[0, 100]} tick={AXIS_TICK} axisLine={false} tickLine={false} width={34} />
              <Tooltip
                content={<ChartTooltip />}
                cursor={{ stroke: 'var(--border-glow)', strokeWidth: 1, strokeDasharray: '3 3' }}
              />
              <Area
                type="monotone"
                dataKey="risk"
                stroke="#D89A7B"
                strokeWidth={2}
                fill="url(#riskTrendFill)"
                activeDot={{ r: 5, fill: '#D89A7B', stroke: 'var(--bg-card)', strokeWidth: 2 }}
                animationDuration={600}
                animationEasing="ease-out"
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
}
