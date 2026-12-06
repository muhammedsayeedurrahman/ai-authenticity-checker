/**
 * Shared forensic risk-level utilities (Dark Royal Obsidian & Champagne Gold palette).
 */

const HIGH_THRESHOLD = 70;
const MEDIUM_THRESHOLD = 40;

export function normalizeScore(score) {
  if (score == null) return 0;
  const n = Number(score);
  if (Number.isNaN(n) || n < 0) return 0;
  if (n <= 1) return n * 100;
  return Math.min(n, 100);
}

export function getRiskColor(pct) {
  if (pct > HIGH_THRESHOLD) return 'var(--risk-critical)';
  if (pct > MEDIUM_THRESHOLD) return 'var(--risk-caution)';
  return 'var(--risk-clear)';
}

export function getRiskColorRaw(pct) {
  if (pct > HIGH_THRESHOLD) return '#C95A6B';
  if (pct > MEDIUM_THRESHOLD) return '#D19A4A';
  return '#4F9A78';
}

export function getRiskBg(pct) {
  if (pct > HIGH_THRESHOLD) return 'rgba(97,43,58,0.34)';
  if (pct > MEDIUM_THRESHOLD) return 'rgba(209,154,74,0.14)';
  return 'rgba(79,154,120,0.14)';
}

export function getRiskBorder(pct) {
  if (pct > HIGH_THRESHOLD) return 'rgba(201,90,107,0.38)';
  if (pct > MEDIUM_THRESHOLD) return 'rgba(209,154,74,0.34)';
  return 'rgba(79,154,120,0.34)';
}

export function getRiskLabel(pct) {
  if (pct > HIGH_THRESHOLD) return 'Flagged for Review';
  if (pct > MEDIUM_THRESHOLD) return 'Inconclusive';
  return 'Low Risk';
}

export function getRiskLevel(pct) {
  if (pct > HIGH_THRESHOLD) return 'High Risk';
  if (pct > MEDIUM_THRESHOLD) return 'Inconclusive';
  return 'Low Risk';
}

export function getRiskGlow(pct) {
  if (pct > HIGH_THRESHOLD) return 'rgba(201,90,107,0.24)';
  if (pct > MEDIUM_THRESHOLD) return 'rgba(209,154,74,0.24)';
  return 'rgba(79,154,120,0.24)';
}

const CRITICAL_KEYWORDS = ['critical', 'fake', 'manipulat', 'deepfake', 'synthetic', 'forged', 'altered'];
const CAUTION_KEYWORDS = ['medium', 'suspicious', 'caution', 'uncertain', 'inconclusive', 'partial'];
const CLEAR_KEYWORDS = ['authentic', 'genuine', 'real', 'clear', 'low'];

export function classifyVerdict(verdict, riskScore) {
  if (riskScore != null && typeof riskScore === 'number') {
    if (riskScore > HIGH_THRESHOLD) return 'critical';
    if (riskScore > MEDIUM_THRESHOLD) return 'caution';
    return 'clear';
  }

  const lower = (verdict || '').toLowerCase();
  if (CRITICAL_KEYWORDS.some((kw) => lower.includes(kw))) return 'critical';
  if (CAUTION_KEYWORDS.some((kw) => lower.includes(kw))) return 'caution';
  if (CLEAR_KEYWORDS.some((kw) => lower.includes(kw))) return 'clear';

  return 'caution';
}
