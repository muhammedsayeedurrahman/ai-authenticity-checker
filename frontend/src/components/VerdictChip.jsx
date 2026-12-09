import React from 'react';
import { AlertTriangle, CheckCircle, ShieldAlert } from 'lucide-react';
import { classifyVerdict } from '../utils/risk';

const TIERS = {
  critical: {
    Icon: ShieldAlert,
    className: 'bg-risk-criticalDim text-risk-critical border-[rgba(225,29,72,0.24)]',
  },
  caution: {
    Icon: AlertTriangle,
    className: 'bg-risk-cautionDim text-risk-caution border-[rgba(217,119,6,0.26)]',
  },
  clear: {
    Icon: CheckCircle,
    className: 'bg-risk-clearDim text-risk-clear border-[rgba(5,150,105,0.24)]',
  },
};

/** Compact status pill for table rows — uses classifyVerdict's tier classification. */
export default function VerdictChip({ verdict, riskScore }) {
  if (!verdict) return null;

  const tier = classifyVerdict(verdict, riskScore);
  const { Icon, className } = TIERS[tier];

  return (
    <span className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full border text-[11px] font-semibold truncate max-w-[160px] ${className}`}>
      <Icon size={11} className="flex-shrink-0" />
      <span className="truncate">{verdict}</span>
    </span>
  );
}
