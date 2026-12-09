import React from 'react';
import {
  AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
} from 'recharts';
import { Activity } from 'lucide-react';
import { normalizeScore, getRiskColorRaw } from '../utils/risk';
import { parseFrameDetails } from '../utils/frameParser';

const AXIS_TICK = { fill: 'var(--text-3)', fontSize: 11, fontWeight: 600 };

function ChartTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const { risk, time, frame } = payload[0].payload;
  return (
    <div className="p-2.5 rounded-xl bg-bg-elevated border border-border-mid shadow-md text-xs">
      <p className="text-text-3 font-semibold mb-0.5">Frame {frame} &middot; {time}</p>
      <p className="font-mono font-semibold" style={{ color: getRiskColorRaw(risk) }}>
        {risk.toFixed(1)}% risk
      </p>
    </div>
  );
}

export default function VideoRiskTimeline({ framesRawStr }) {
  const rows = parseFrameDetails(framesRawStr);
  if (rows.length === 0) return null;

  const data = rows.map((row) => ({
    frame: row[0],
    time: row[1],
    risk: normalizeScore(row[2]),
  }));

  return (
    <div className="card space-y-3">
      <div className="flex items-center gap-2">
        <Activity size={14} className="text-accent" />
        <span className="label-tag">Temporal Risk Curve</span>
      </div>

      <div className="h-[180px] bg-bg-inset p-2 rounded-xl border border-border-dim shadow-sm">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={data} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
            <defs>
              <linearGradient id="videoTimelineFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#D9481E" stopOpacity={0.4} />
                <stop offset="100%" stopColor="#D9481E" stopOpacity={0} />
              </linearGradient>
            </defs>
            <CartesianGrid stroke="rgba(139, 92, 246, 0.12)" vertical={false} />
            <XAxis
              dataKey="frame"
              tick={AXIS_TICK}
              axisLine={false}
              tickLine={false}
              minTickGap={24}
              label={{ value: 'Frame', position: 'insideBottom', offset: -2, fill: 'var(--text-3)', fontSize: 10, fontWeight: 700 }}
            />
            <YAxis domain={[0, 100]} tick={AXIS_TICK} axisLine={false} tickLine={false} width={32} />
            <Tooltip content={<ChartTooltip />} cursor={{ stroke: '#D9481E' }} />
            <Area
              type="monotone"
              dataKey="risk"
              stroke="#D9481E"
              strokeWidth={2.5}
              fill="url(#videoTimelineFill)"
              animationDuration={800}
              animationEasing="ease-out"
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
