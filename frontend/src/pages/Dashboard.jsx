import React, { useEffect, useState, useCallback, useMemo, useRef } from 'react';
import { motion } from 'framer-motion';
import {
  Image,
  Film,
  Mic,
  Layers,
  Clock,
  AlertTriangle,
  ShieldAlert,
  Cpu,
  Upload,
  FileSearch,
  ArrowUpRight,
  Timer,
  LayoutDashboard,
  Scale,
  CheckCircle2,
  Info,
  Search,
  X,
  RefreshCw,
} from 'lucide-react';
import { Link, useNavigate } from 'react-router-dom';
import useForensicStore from '../store/useForensicStore';
import { forensicApi } from '../services/api';
import PageHeader from '../components/PageHeader';
import EmptyDashboard from '../components/EmptyDashboard';
import { PROOFYX_MEDIA } from '../data/mediaLibrary';
import RiskGauge from '../components/RiskGauge';
import RiskBadge from '../components/RiskBadge';
import VerdictChip from '../components/VerdictChip';
import AnimatedNumber from '../components/AnimatedNumber';
import RiskTrendChart from '../components/RiskTrendChart';
import RiskDistributionChart from '../components/RiskDistributionChart';
import ScoreBar from '../components/ScoreBar';
import { staggerFadeUp } from '../utils/animations';
import { normalizeScore, getRiskColorRaw, getRiskLevel } from '../utils/risk';
import { formatRelativeTime, detectMediaRoute } from '../utils/format';

const MEDIA_ICONS = {
  image: Image,
  video: Film,
  audio: Mic,
  document: FileSearch,
  multimodal: Layers,
};

const MODALITY_ACTIONS = [
  { to: '/image', label: 'Image', icon: Image },
  { to: '/video', label: 'Video', icon: Film },
  { to: '/audio', label: 'Audio', icon: Mic },
  { to: '/document', label: 'Document', icon: FileSearch },
  { to: '/multimodal', label: 'Multimodal', icon: Layers },
];

function formatCaseId(item) {
  if (!item?.id) return '—';
  const raw = String(item.id);
  return raw.length > 10 ? `CASE-${raw.slice(0, 8).toUpperCase()}` : `CASE-${raw.toUpperCase()}`;
}

function getTierForScore(score) {
  const pct = normalizeScore(score);
  if (pct > 70) return 'critical';
  if (pct > 40) return 'caution';
  return 'clear';
}

function requiresPriorityReview(item) {
  const pct = normalizeScore(item.risk_score);
  const verdict = (item.verdict || '').toUpperCase();
  return (
    pct > 40 ||
    verdict.includes('AI') ||
    verdict.includes('FAKE') ||
    verdict.includes('MANIPULAT') ||
    verdict.includes('SUSPICIOUS') ||
    verdict.includes('INCONCLUSIVE') ||
    verdict.includes('UNCERTAIN') ||
    verdict.includes('FORGED')
  );
}

export default function Dashboard() {
  const {
    history,
    historyTotal,
    isHistoryLoading,
    hasFetchedHistory,
    historyError,
    fetchHistory,
    systemStatus,
    fetchStatus,
    isStatusLoading,
    setPendingFile,
  } = useForensicStore();

  const navigate = useNavigate();
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef(null);

  // Investigation search & filter state
  const [searchQuery, setSearchQuery] = useState('');
  const [mediaFilter, setMediaFilter] = useState('all');
  const [riskFilter, setRiskFilter] = useState('all');

  // Selected-case inline inspection drawer state
  const [selectedCase, setSelectedCase] = useState(null);
  const [caseDetail, setCaseDetail] = useState(null);
  const [caseDetailLoading, setCaseDetailLoading] = useState(false);
  const [caseDetailError, setCaseDetailError] = useState(null);
  const activeDetailIdRef = useRef(null);

  useEffect(() => {
    fetchHistory(50);
    fetchStatus();
  }, [fetchHistory, fetchStatus]);

  const handleQuickFile = useCallback((e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setPendingFile(file);
    navigate(detectMediaRoute(file));
  }, [navigate, setPendingFile]);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    setPendingFile(file);
    navigate(detectMediaRoute(file));
  }, [navigate, setPendingFile]);

  const handleInspectCase = useCallback(async (item) => {
    if (!item?.id) return;
    setSelectedCase(item);
    activeDetailIdRef.current = item.id;
    setCaseDetail(null);
    setCaseDetailError(null);
    setCaseDetailLoading(true);
    try {
      const res = await forensicApi.getAnalysis(item.id);
      if (activeDetailIdRef.current === item.id) {
        setCaseDetail(res?.data || res || item);
      }
    } catch {
      if (activeDetailIdRef.current === item.id) {
        setCaseDetailError('Could not load extended details; showing summary record.');
        setCaseDetail(item);
      }
    } finally {
      if (activeDetailIdRef.current === item.id) {
        setCaseDetailLoading(false);
      }
    }
  }, []);

  // Pipeline availability — never fabricate a fallback count
  const hasModelStatus = Array.isArray(systemStatus?.loaded_models);
  const modelsOnline = hasModelStatus ? systemStatus.loaded_models.length : null;
  const pipelineValue = isStatusLoading
    ? 'Checking…'
    : modelsOnline === null
      ? 'Unavailable'
      : modelsOnline > 0
        ? `${modelsOnline} active`
        : 'Offline';

  // Sample-scoped statistics
  const sampleCount = history.length;
  const riskCounts = useMemo(
    () =>
      history.reduce(
        (acc, item) => {
          const tier = getTierForScore(item.risk_score);
          acc[tier] += 1;
          return acc;
        },
        { clear: 0, caution: 0, critical: 0 },
      ),
    [history],
  );

  const avgRisk = sampleCount > 0
    ? history.reduce((sum, item) => sum + normalizeScore(item.risk_score), 0) / sampleCount
    : 0;

  const timedSamples = useMemo(
    () => history.filter((item) => typeof item.processing_time_ms === 'number' && item.processing_time_ms > 0),
    [history],
  );
  const avgProcessingSec = timedSamples.length > 0
    ? timedSamples.reduce((sum, item) => sum + item.processing_time_ms, 0) / timedSamples.length / 1000
    : null;

  // Apply search & filter controls
  const hasActiveFilters = searchQuery.trim() !== '' || mediaFilter !== 'all' || riskFilter !== 'all';

  const filteredHistory = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return history.filter((item) => {
      if (mediaFilter !== 'all' && item.media_type !== mediaFilter) return false;
      if (riskFilter !== 'all' && getTierForScore(item.risk_score) !== riskFilter) return false;
      if (q) {
        const caseId = formatCaseId(item).toLowerCase();
        const fileName = (item.file_name || '').toLowerCase();
        const verdict = (item.verdict || '').toLowerCase();
        if (!caseId.includes(q) && !fileName.includes(q) && !verdict.includes(q)) return false;
      }
      return true;
    });
  }, [history, searchQuery, mediaFilter, riskFilter]);

  // Priority review queue: explicitly includes flagged, medium-risk, and inconclusive verdicts, sorted by risk descending
  const priorityQueue = useMemo(
    () =>
      filteredHistory
        .filter(requiresPriorityReview)
        .sort((a, b) => normalizeScore(b.risk_score) - normalizeScore(a.risk_score))
        .slice(0, 8),
    [filteredHistory],
  );

  const recentScans = useMemo(() => filteredHistory.slice(0, 10), [filteredHistory]);

  const clearFilters = () => {
    setSearchQuery('');
    setMediaFilter('all');
    setRiskFilter('all');
  };

  // 1. Initial loading skeleton (never flash EmptyDashboard before fetch completes)
  if (!hasFetchedHistory && isHistoryLoading) {
    return (
      <div className="space-y-6 pb-8" aria-busy="true" aria-label="Loading investigation overview">
        <div className="skeleton h-16 w-full rounded-lg" />
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
          {[1, 2, 3, 4].map((i) => (
            <div key={i} className="card p-4 space-y-3">
              <div className="skeleton h-3 w-24 rounded" />
              <div className="skeleton h-7 w-16 rounded" />
              <div className="skeleton h-3 w-32 rounded" />
            </div>
          ))}
        </div>
        <div className="card p-5 space-y-3">
          <div className="skeleton h-4 w-48 rounded" />
          <div className="skeleton h-32 w-full rounded" />
        </div>
      </div>
    );
  }

  // 2. Successful empty state (only when fetch succeeded with 0 records and no API error)
  if (hasFetchedHistory && !isHistoryLoading && !historyError && historyTotal === 0) {
    return (
      <motion.div initial="hidden" animate="visible" className="space-y-6">
        <EmptyDashboard />
      </motion.div>
    );
  }

  return (
    <motion.div
      initial="hidden"
      animate="visible"
      className="space-y-6 pb-8"
      onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
      onDragLeave={() => setDragOver(false)}
      onDrop={handleDrop}
    >
      {/* 1. Investigation Overview Header */}
      <motion.div variants={staggerFadeUp} custom={0}>
        <PageHeader
          icon={LayoutDashboard}
          title="Investigation Overview"
          subtitle="Evidence triage, priority review queue, and sample-scoped forensic telemetry"
          badge={sampleCount > 0 ? `Sample: ${sampleCount} of ${historyTotal}` : undefined}
          actions={
            <div className="flex items-center gap-2">
              <Link to="/legal" className="btn-ghost text-xs">
                <Scale size={14} />
                Legal Intelligence
              </Link>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="btn-primary text-xs"
              >
                <Upload size={14} />
                New Analysis
              </button>
            </div>
          }
        />
      </motion.div>

      {/* API Error Banner (never masquerades as empty state) */}
      {historyError && (
        <div
          role="alert"
          className="card p-4 border-risk-critical/45 bg-risk-critical-dim flex flex-wrap items-center justify-between gap-3 text-xs"
        >
          <div className="flex items-center gap-2.5 text-text-1">
            <AlertTriangle size={15} className="text-risk-critical flex-shrink-0" />
            <span>Unable to fetch investigation history: {historyError}</span>
          </div>
          <button
            type="button"
            onClick={() => fetchHistory(50)}
            className="btn-ghost !py-1 !px-3 text-xs"
          >
            <RefreshCw size={12} />
            Retry
          </button>
        </div>
      )}

      {/* 2. Start an Investigation Action Strip */}
      <motion.div
        variants={staggerFadeUp}
        custom={1}
        className={`card p-4 sm:p-5 transition-colors ${dragOver ? 'border-accent bg-accent-dim' : ''
          }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="image/*,video/*,audio/*"
          onChange={handleQuickFile}
          className="hidden"
          aria-label="Upload evidence file for forensic analysis"
        />

        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="flex items-center gap-4 min-w-0">
            <div className="hidden xl:block w-28 h-16 rounded-lg overflow-hidden border border-border-dim bg-[#0B0A0A] flex-shrink-0">
              <img
                src={PROOFYX_MEDIA.hero.poster}
                alt={PROOFYX_MEDIA.hero.alt}
                className="w-full h-full object-cover opacity-95"
              />
            </div>
            <div className="space-y-1">
              <p className="text-sm font-semibold text-text-1">Start an investigation</p>
              <p className="text-xs text-text-2">
                Drop an image, video, audio recording, or scanned document image (JPG, PNG, WEBP) anywhere on this workspace — or select a pipeline directly.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {MODALITY_ACTIONS.map(({ to, label, icon: Icon }) => (
              <Link
                key={to}
                to={to}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium bg-bg-inset hover:bg-accent-dim text-text-1 hover:text-accent border border-border-dim hover:border-accent/30 transition-colors"
              >
                <Icon size={13} />
                {label}
              </Link>
            ))}
          </div>
        </div>
      </motion.div>

      {/* 3. Primary 4-Card KPI Row + Secondary Pipeline Strip */}
      <motion.div variants={staggerFadeUp} custom={2} className="space-y-3">
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
          <div className="card p-4 flex flex-col justify-between">
            <div className="flex items-center justify-between mb-2">
              <span className="label-tag">Total analyses</span>
              <FileSearch size={14} className="text-text-3" />
            </div>
            <p className="font-mono text-2xl font-semibold text-text-1 tabular-nums">
              <AnimatedNumber value={historyTotal} />
            </p>
            <p className="text-[11px] text-text-3 mt-1">All recorded cases</p>
          </div>

          <button
            type="button"
            onClick={() => setRiskFilter((f) => (f === 'critical' ? 'all' : 'critical'))}
            className={`card p-4 text-left flex flex-col justify-between transition-colors ${riskFilter === 'critical' ? 'border-risk-critical/60 bg-risk-critical-dim/40' : 'card-hover'
              }`}
          >
            <div className="flex items-center justify-between mb-2">
              <span className="label-tag">Flagged for review</span>
              <ShieldAlert size={14} className="text-risk-critical" />
            </div>
            <p className="font-mono text-2xl font-semibold text-risk-critical tabular-nums">
              <AnimatedNumber value={riskCounts.critical} />
            </p>
            <p className="text-[11px] text-text-3 mt-1">Risk &gt; 70% (of {sampleCount} sampled)</p>
          </button>

          <button
            type="button"
            onClick={() => setRiskFilter((f) => (f === 'caution' ? 'all' : 'caution'))}
            className={`card p-4 text-left flex flex-col justify-between transition-colors ${riskFilter === 'caution' ? 'border-risk-caution/60 bg-risk-caution-dim/40' : 'card-hover'
              }`}
          >
            <div className="flex items-center justify-between mb-2">
              <span className="label-tag">Medium-risk cases</span>
              <AlertTriangle size={14} className="text-risk-caution" />
            </div>
            <p className="font-mono text-2xl font-semibold text-risk-caution tabular-nums">
              <AnimatedNumber value={riskCounts.caution} />
            </p>
            <p className="text-[11px] text-text-3 mt-1">40–70% risk — needs review</p>
          </button>

          <button
            type="button"
            onClick={() => setRiskFilter((f) => (f === 'clear' ? 'all' : 'clear'))}
            className={`card p-4 text-left flex flex-col justify-between transition-colors ${riskFilter === 'clear' ? 'border-risk-clear/60 bg-risk-clear-dim/40' : 'card-hover'
              }`}
          >
            <div className="flex items-center justify-between mb-2">
              <span className="label-tag">Low-risk cases</span>
              <CheckCircle2 size={14} className="text-risk-clear" />
            </div>
            <p className="font-mono text-2xl font-semibold text-risk-clear tabular-nums">
              <AnimatedNumber value={riskCounts.clear} />
            </p>
            <p className="text-[11px] text-text-3 mt-1">Risk &le; 40% (not proof of origin)</p>
          </button>
        </div>

        {/* Secondary Technical Telemetry Bar */}
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5 rounded-lg bg-bg-card border border-border-dim text-xs">
          <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-text-2">
            <span className="inline-flex items-center gap-1.5 font-mono">
              <Timer size={13} className="text-accent" />
              Avg processing:{' '}
              <strong className="text-text-1">
                {avgProcessingSec !== null ? `${avgProcessingSec.toFixed(1)}s` : '—'}
              </strong>
              {timedSamples.length > 0 && (
                <span className="text-text-3">(n={timedSamples.length})</span>
              )}
            </span>
            <Link
              to="/system"
              className="inline-flex items-center gap-1.5 font-mono text-text-2 hover:text-text-1"
            >
              <Cpu size={13} className="text-accent" />
              Pipeline: <strong className="text-text-1">{pipelineValue}</strong>
            </Link>
          </div>

          <span className="text-[11px] text-text-3 inline-flex items-center gap-1.5">
            <Info size={12} />
            Metrics reflect recent {sampleCount} of {historyTotal} database records.
          </span>
        </div>
      </motion.div>

      {/* 4. Investigation Search & Filter Bar */}
      <motion.div variants={staggerFadeUp} custom={3} className="card p-3.5">
        <div className="flex flex-col md:flex-row md:items-center gap-2.5">
          <div className="relative flex-1">
            <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-text-3 pointer-events-none" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search by Case ID, filename, or verdict…"
              aria-label="Search investigations by Case ID, filename, or verdict"
              className="field-input !pl-9 !py-2 text-xs w-full"
            />
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              value={mediaFilter}
              onChange={(e) => setMediaFilter(e.target.value)}
              aria-label="Filter by media type"
              className="field-input !py-2 text-xs w-auto min-w-[128px]"
            >
              <option value="all">All media</option>
              <option value="image">Image</option>
              <option value="video">Video</option>
              <option value="audio">Audio</option>
              <option value="document">Document</option>
              <option value="multimodal">Multimodal</option>
            </select>

            <select
              value={riskFilter}
              onChange={(e) => setRiskFilter(e.target.value)}
              aria-label="Filter by risk tier"
              className="field-input !py-2 text-xs w-auto min-w-[148px]"
            >
              <option value="all">All risk tiers</option>
              <option value="critical">High Risk (&gt; 70%)</option>
              <option value="caution">Medium Risk (40–70%)</option>
              <option value="clear">Low Risk (&le; 40%)</option>
            </select>

            {hasActiveFilters && (
              <button
                type="button"
                onClick={clearFilters}
                className="btn-ghost !py-2 !px-3 text-xs"
              >
                <X size={13} />
                Clear
              </button>
            )}
          </div>
        </div>
      </motion.div>

      {/* Inline Selected-Case Investigation Detail Panel */}
      {selectedCase && (
        <div className="card p-5 border-accent/45 space-y-4">
          <div className="flex flex-wrap items-start justify-between gap-3 border-b border-border-dim pb-3">
            <div className="space-y-1">
              <div className="flex items-center gap-2 flex-wrap">
                <span className="font-mono text-xs font-semibold text-accent">
                  {formatCaseId(selectedCase)}
                </span>
                <span className="text-xs text-text-3 capitalize">· {selectedCase.media_type}</span>
                <RiskBadge score={selectedCase.risk_score} />
              </div>
              <p className="text-sm font-semibold text-text-1">
                {selectedCase.file_name || `${selectedCase.media_type} investigation`}
              </p>
            </div>

            <div className="flex items-center gap-2">
              <Link
                to={`/history?case=${encodeURIComponent(selectedCase.id)}`}
                className="btn-ghost !py-1.5 !px-3 text-xs"
              >
                Open in History
                <ArrowUpRight size={13} />
              </Link>
              <button
                type="button"
                onClick={() => {
                  setSelectedCase(null);
                  setCaseDetail(null);
                  activeDetailIdRef.current = null;
                }}
                aria-label="Close case details"
                className="p-1.5 rounded-md bg-bg-inset border border-border-dim text-text-2 hover:text-text-1"
              >
                <X size={14} />
              </button>
            </div>
          </div>

          {caseDetailLoading ? (
            <div className="space-y-2.5">
              <div className="skeleton h-4 w-56 rounded" />
              <div className="skeleton h-16 w-full rounded" />
            </div>
          ) : (
            <div className="space-y-4">
              {caseDetailError && (
                <p className="text-[11px] text-risk-caution font-mono">{caseDetailError}</p>
              )}

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                <div className="inset-panel p-3">
                  <span className="text-[10px] font-mono uppercase text-text-3 block">Risk Score</span>
                  <span
                    className="font-mono text-base font-semibold"
                    style={{ color: getRiskColorRaw(normalizeScore((caseDetail || selectedCase).risk_score)) }}
                  >
                    {normalizeScore((caseDetail || selectedCase).risk_score).toFixed(1)}%
                  </span>
                </div>
                <div className="inset-panel p-3">
                  <span className="text-[10px] font-mono uppercase text-text-3 block">Risk Band</span>
                  <span className="text-xs font-medium text-text-1">
                    {getRiskLevel(normalizeScore((caseDetail || selectedCase).risk_score))}
                  </span>
                </div>
                <div className="inset-panel p-3">
                  <span className="text-[10px] font-mono uppercase text-text-3 block">Model Verdict</span>
                  <span className="text-xs font-medium text-text-1">
                    {(caseDetail || selectedCase).verdict || '—'}
                  </span>
                </div>
                <div className="inset-panel p-3">
                  <span className="text-[10px] font-mono uppercase text-text-3 block">Confidence</span>
                  <span className="font-mono text-xs uppercase text-text-1">
                    {(caseDetail || selectedCase).confidence || '—'}
                  </span>
                </div>
              </div>

              {caseDetail?.model_scores && Object.keys(caseDetail.model_scores).length > 0 && (
                <div className="space-y-1.5">
                  <p className="text-[11px] font-mono uppercase tracking-wider text-text-3">Per-Model Scores</p>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-1">
                    {Object.entries(caseDetail.model_scores).map(([name, score]) => (
                      <ScoreBar key={name} name={name} score={score} />
                    ))}
                  </div>
                </div>
              )}

              {caseDetail?.explanation && (
                <div className="space-y-1">
                  <p className="text-[11px] font-mono uppercase tracking-wider text-text-3">Explanation</p>
                  <p className="text-xs text-text-2 leading-relaxed">{caseDetail.explanation}</p>
                </div>
              )}

              <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-[11px] font-mono text-text-3 pt-2 border-t border-border-dim">
                <span>Recorded: {formatRelativeTime((caseDetail || selectedCase).created_at || (caseDetail || selectedCase).timestamp)}</span>
                {caseDetail?.processing_time_ms > 0 && (
                  <span>Duration: {(caseDetail.processing_time_ms / 1000).toFixed(2)}s</span>
                )}
                {caseDetail?.fusion_mode && <span>Mode: {caseDetail.fusion_mode}</span>}
                {(caseDetail?.file_hash || caseDetail?.sha256) && (
                  <span className="truncate max-w-[260px]" title={caseDetail.file_hash || caseDetail.sha256}>
                    SHA-256: {caseDetail.file_hash || caseDetail.sha256}
                  </span>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* 5. Priority Review Queue */}
      <motion.div variants={staggerFadeUp} custom={4} className="card overflow-hidden !p-0">
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-border-dim bg-bg-inset/40">
          <div className="flex items-center gap-2">
            <ShieldAlert size={15} className="text-risk-critical" />
            <div>
              <span className="text-xs font-semibold text-text-1 block">Priority Review Queue</span>
              <span className="text-[11px] text-text-3">
                High-risk, medium-risk, and inconclusive cases ordered by risk score
              </span>
            </div>
          </div>
          <Link
            to="/complaint"
            className="text-xs font-medium text-accent hover:underline inline-flex items-center gap-1"
          >
            Complaint Workbench
            <ArrowUpRight size={13} />
          </Link>
        </div>

        {priorityQueue.length === 0 ? (
          <div className="px-5 py-8 text-center text-xs text-text-3">
            {hasActiveFilters
              ? 'No priority cases match the current filters.'
              : `No flagged or review-required cases in the current sample (${sampleCount} records checked).`}
          </div>
        ) : (
          <div className="table-scroll scroll-fade-x">
            <table className="w-full text-sm min-w-[680px]">
              <thead>
                <tr className="text-left text-text-3 text-[11px] bg-bg-inset/60 border-b border-border-dim">
                  <th className="px-5 py-2.5 font-semibold uppercase tracking-wider">Case ID</th>
                  <th className="px-4 py-2.5 font-semibold uppercase tracking-wider">Media</th>
                  <th className="px-4 py-2.5 font-semibold uppercase tracking-wider">File</th>
                  <th className="px-4 py-2.5 font-semibold uppercase tracking-wider">Backend Verdict</th>
                  <th className="px-4 py-2.5 font-semibold uppercase tracking-wider">Risk</th>
                  <th className="px-4 py-2.5 font-semibold uppercase tracking-wider">Date</th>
                  <th className="px-5 py-2.5 font-semibold uppercase tracking-wider text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border-dim">
                {priorityQueue.map((item) => {
                  const Icon = MEDIA_ICONS[item.media_type] || FileSearch;
                  return (
                    <tr key={item.id} className="hover:bg-bg-inset/50 transition-colors">
                      <td className="px-5 py-3 text-xs font-mono text-text-2">
                        {formatCaseId(item)}
                      </td>
                      <td className="px-4 py-3">
                        <span className="inline-flex items-center gap-1.5 text-xs text-text-2 capitalize">
                          <Icon size={13} className="text-text-3" />
                          {item.media_type}
                        </span>
                      </td>
                      <td className="px-4 py-3 text-xs font-medium text-text-1 truncate max-w-[200px]">
                        {item.file_name || '—'}
                      </td>
                      <td className="px-4 py-3">
                        <VerdictChip verdict={item.verdict} riskScore={normalizeScore(item.risk_score)} />
                      </td>
                      <td className="px-4 py-3">
                        <RiskBadge score={item.risk_score} />
                      </td>
                      <td className="px-4 py-3 text-xs font-mono text-text-3">
                        {formatRelativeTime(item.created_at || item.timestamp)}
                      </td>
                      <td className="px-5 py-3 text-right space-x-3">
                        <button
                          type="button"
                          onClick={() => handleInspectCase(item)}
                          className="text-xs font-medium text-accent hover:underline"
                        >
                          Inspect
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </motion.div>

      {/* 6. Recent Investigations Table */}
      {recentScans.length > 0 && (
        <motion.div variants={staggerFadeUp} custom={5} className="card overflow-hidden !p-0">
          <div className="flex items-center justify-between px-5 py-3.5 border-b border-border-dim">
            <div className="flex items-center gap-2">
              <Clock size={14} className="text-accent" />
              <span className="text-xs font-semibold text-text-1">
                Recent Investigations {hasActiveFilters ? `(${filteredHistory.length} matched)` : ''}
              </span>
            </div>
            <Link
              to="/history"
              className="inline-flex items-center gap-1 text-xs font-medium text-accent hover:underline"
            >
              View All Records
              <ArrowUpRight size={13} />
            </Link>
          </div>
          <div className="table-scroll scroll-fade-x">
            <table className="w-full text-sm min-w-[640px]">
              <thead>
                <tr className="text-left text-text-3 text-[11px] bg-bg-inset/60 border-b border-border-dim">
                  <th className="px-5 py-2.5 font-semibold uppercase tracking-wider">Case ID</th>
                  <th className="px-4 py-2.5 font-semibold uppercase tracking-wider">Media</th>
                  <th className="px-4 py-2.5 font-semibold uppercase tracking-wider">File</th>
                  <th className="px-4 py-2.5 font-semibold uppercase tracking-wider">Result</th>
                  <th className="px-4 py-2.5 font-semibold uppercase tracking-wider">Confidence</th>
                  <th className="px-4 py-2.5 font-semibold uppercase tracking-wider">Date</th>
                  <th className="px-5 py-2.5 font-semibold uppercase tracking-wider text-right">Risk</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border-dim">
                {recentScans.map((item) => {
                  const Icon = MEDIA_ICONS[item.media_type] || FileSearch;
                  return (
                    <tr
                      key={item.id}
                      className="hover:bg-bg-inset/50 transition-colors cursor-pointer"
                      onClick={() => handleInspectCase(item)}
                    >
                      <td className="px-5 py-3 text-xs font-mono text-text-2">
                        {formatCaseId(item)}
                      </td>
                      <td className="px-4 py-3">
                        <span className="inline-flex items-center gap-1.5 text-xs text-text-2 capitalize">
                          <Icon size={13} className="text-text-3" />
                          {item.media_type}
                        </span>
                      </td>
                      <td className="px-4 py-3 truncate max-w-[200px] text-xs font-medium text-text-1">
                        {item.file_name || `${item.media_type} analysis`}
                      </td>
                      <td className="px-4 py-3">
                        <VerdictChip verdict={item.verdict} riskScore={normalizeScore(item.risk_score)} />
                      </td>
                      <td className="px-4 py-3 text-xs font-mono text-text-2 uppercase">
                        {item.confidence || '—'}
                      </td>
                      <td className="px-4 py-3 text-xs font-mono text-text-3">
                        {formatRelativeTime(item.created_at || item.timestamp)}
                      </td>
                      <td className="px-5 py-3 text-right">
                        <RiskBadge score={item.risk_score} />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </motion.div>
      )}

      {/* 7. Interactive Analytics: Mean Risk Score + Clickable Trend + Clickable Distribution */}
      <motion.div variants={staggerFadeUp} custom={6} className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-3 card flex flex-col items-center justify-center p-5">
          <RiskGauge
            percentage={avgRisk}
            size={148}
            label="Mean Risk"
            sublabel="Average model risk score across sampled cases — not a verified authenticity rate."
          />
        </div>
        <div className="lg:col-span-6">
          <RiskTrendChart history={filteredHistory} onSelectCase={handleInspectCase} />
        </div>
        <div className="lg:col-span-3">
          <RiskDistributionChart
            counts={riskCounts}
            total={historyTotal}
            sampleSize={sampleCount}
            activeTier={riskFilter}
            onSelectTier={setRiskFilter}
          />
        </div>
      </motion.div>
    </motion.div>
  );
}
