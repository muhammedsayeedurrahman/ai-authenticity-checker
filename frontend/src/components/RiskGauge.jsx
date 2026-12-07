import React, { useEffect, useId, useState } from 'react';
import { getRiskBorder, getRiskColorRaw, getRiskLevel } from '../utils/risk';
import AnimatedNumber from './AnimatedNumber';

export default function RiskGauge({
  percentage = 0,
  label = 'Mean Risk Score',
  sublabel = null,
  size = 168,
  strokeWidth = 9,
  showBadge = true,
}) {
  const [animated, setAnimated] = useState(false);
  const rawId = useId();
  const safeId = rawId.replace(/:/g, '');

  const center = size / 2;
  const radius = (size - strokeWidth * 2 - 8) / 2;
  const circumference = 2 * Math.PI * radius;
  const color = getRiskColorRaw(percentage);
  const borderColor = getRiskBorder(percentage);
  const clamped = Math.min(100, Math.max(0, percentage));
  const offset = animated ? ((100 - clamped) / 100) * circumference : circumference;

  useEffect(() => {
    const t = setTimeout(() => setAnimated(true), 60);
    return () => clearTimeout(t);
  }, [percentage]);

  return (
    <div className="flex flex-col items-center justify-center">
      <div
        className="relative flex items-center justify-center"
        style={{
          width: size,
          height: size,
          opacity: animated ? 1 : 0,
          transition: 'opacity 0.25s ease',
        }}
      >
        <svg
          width={size}
          height={size}
          viewBox={`0 0 ${size} ${size}`}
          className="overflow-visible"
          style={{ transform: 'rotate(-90deg)' }}
          aria-labelledby={`gauge-title-${safeId}`}
        >
          <title id={`gauge-title-${safeId}`}>{label}: {percentage.toFixed(1)}%</title>

          {/* Background Track */}
          <circle
            cx={center}
            cy={center}
            r={radius}
            fill="none"
            stroke="var(--border-dim)"
            strokeWidth={strokeWidth}
          />

          {/* Active Arc */}
          <circle
            cx={center}
            cy={center}
            r={radius}
            fill="none"
            stroke={color}
            strokeWidth={strokeWidth}
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={offset}
            style={{
              transition: 'stroke-dashoffset 0.9s cubic-bezier(0.22, 1, 0.36, 1)',
            }}
          />
        </svg>

        {/* Center Readout */}
        <div className="absolute inset-0 flex flex-col items-center justify-center text-center p-2 pointer-events-none">
          <div className="flex items-baseline justify-center font-mono font-semibold tracking-tight leading-none text-text-1 tabular-nums">
            <span className="text-2xl sm:text-3xl">
              <AnimatedNumber value={percentage} decimals={1} />
            </span>
            <span className="text-sm text-text-3 ml-0.5">%</span>
          </div>

          {label && (
            <span className="text-[11px] font-medium uppercase tracking-[0.08em] text-text-3 mt-1.5 truncate max-w-[116px]">
              {label}
            </span>
          )}
        </div>
      </div>

      {showBadge && (
        <div
          className="mt-2.5 px-2.5 py-0.5 rounded text-[11px] font-mono font-medium uppercase tracking-wider flex items-center gap-1.5"
          style={{
            background: `${color}12`,
            color,
            border: `1px solid ${borderColor}`,
          }}
        >
          <span className="w-1.5 h-1.5 rounded-full" style={{ backgroundColor: color }} />
          {getRiskLevel(percentage)}
        </div>
      )}

      {sublabel && (
        <p className="text-[11px] text-text-3 text-center mt-2 max-w-[230px] leading-relaxed">
          {sublabel}
        </p>
      )}
    </div>
  );
}
