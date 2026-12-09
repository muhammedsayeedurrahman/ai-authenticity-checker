/**
 * Shared forensic risk-level utilities (Matte Obsidian + Warm Ivory + Burnished Copper palette).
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

export function getRiskColorRaw(pct) {
  if (pct > HIGH_THRESHOLD) return '#D45B54';
  if (pct > MEDIUM_THRESHOLD) return '#D89A7B';
  return '#5FA382';
}

export function getRiskBg(pct) {
  if (pct > HIGH_THRESHOLD) return 'rgba(143,45,45,0.30)';
  if (pct > MEDIUM_THRESHOLD) return 'rgba(216,154,123,0.16)';
  return 'rgba(95,163,130,0.14)';
}

export function getRiskBorder(pct) {
  if (pct > HIGH_THRESHOLD) return 'rgba(212,91,84,0.45)';
  if (pct > MEDIUM_THRESHOLD) return 'rgba(216,154,123,0.38)';
  return 'rgba(95,163,130,0.36)';
}

/**
 * Threshold-derived risk band label.
 * Never labels numeric medium-risk scores as a model-level "Inconclusive" verdict.
 */
export function getRiskLevel(pct) {
  if (pct > HIGH_THRESHOLD) return 'High Risk';
  if (pct > MEDIUM_THRESHOLD) return 'Medium Risk — Needs Review';
  return 'Low Risk';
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
