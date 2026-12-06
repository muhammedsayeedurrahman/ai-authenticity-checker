import React, { useEffect, useState, useCallback, useRef } from 'react';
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
} from 'lucide-react';
import { Link, useNavigate } from 'react-router-dom';
import useForensicStore from '../store/useForensicStore';
import PageHeader from '../components/PageHeader';
import EmptyDashboard from '../components/EmptyDashboard';
import RiskGauge from '../components/RiskGauge';
import RiskBadge from '../components/RiskBadge';
import VerdictChip from '../components/VerdictChip';
import AnimatedNumber from '../components/AnimatedNumber';
import RiskTrendChart from '../components/RiskTrendChart';
import RiskDistributionChart from '../components/RiskDistributionChart';
import { staggerFadeUp } from '../utils/animations';
import { normalizeScore } from '../utils/risk';
import { formatRelativeTime, detectMediaRoute } from '../utils/format';

const MEDIA_ICONS = {
  image: Image,
  video: Film,
  audio: Mic,
  document: FileSearch,
  multimodal: Layers,
};

const MODALITY_ACTIONS = [
  { to: '/image',      label: 'Image',      icon: Image },
  { to: '/video',      label: 'Video',      icon: Film },
  { to: '/audio',      label: 'Audio',      icon: Mic },
  { to: '/document',   label: 'Document',   icon: FileSearch },
  { to: '/multimodal', label: 'Multimodal', icon: Layers },
];

function formatCaseId(item) {
  if (!item?.id) return '—';
  const raw = String(item.id);
  return raw.length > 10 ? `CASE-${raw.slice(0, 8).toUpperCase()}` : `CASE-${raw.toUpperCase()}`;
}

export default function Dashboard() {
  const {
    history,
    historyTotal,
    fetchHistory,
    systemStatus,
    fetchStatus,
    isStatusLoading,
    setPendingFile,
  } = useForensicStore();

  const navigate = useNavigate();
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef(null);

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

  // Pipeline availability — never invent a fallback count like 7
  const hasModelStatus = Array.isArray(systemStatus?.loaded_models);
  const modelsOnline = hasModelStatus ? systemStatus.loaded_models.length : null;
  const pipelineValue = isStatusLoading
    ? 'Loading…'
    : modelsOnline === null
      ? 'Unknown'
      : modelsOnline > 0
        ? `${modelsOnline} active`
        : 'Unavailable';

  // Accurate sample-scoped statistics
  const sampleCount = history.length;
  const riskCounts = history.reduce(
    (acc, item) => {
      const pct = normalizeScore(item.risk_score);
      if (pct > 70) acc.critical += 1;
      else if (pct > 40) acc.caution += 1;
      else acc.clear += 1;
      return acc;
    },
    { clear: 0, caution: 0, critical: 0 },
  );

  const avgRisk = sampleCount > 0
    ? history.reduce((sum, item) => sum + normalizeScore(item.risk_score), 0) / sampleCount
    : 0;

  const timedSamples = history.filter((item) => typeof item.processing_time_ms === 'number' && item.processing_time_ms > 0);
  const avgProcessingSec = timedSamples.length > 0
    ? timedSamples.reduce((sum, item) => sum + item.processing_time_ms, 0) / timedSamples.length / 1000
    : null;

  // Priority review queue: cases requiring human review (flagged or inconclusive)
  const priorityQueue = history
    .filter((item) => {
      const pct = normalizeScore(item.risk_score);
      const verdict = (item.verdict || '').toUpperCase();
      return pct > 40 || verdict.includes('AI') || verdict.includes('MANIPULAT') || verdict.includes('SUSPICIOUS');
    })
    .slice(0, 6);

  const recentScans = history.slice(0, 8);

  if (historyTotal === 0 && !isStatusLoading) {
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
          subtitle="Evidence triage, priority review queue, and forensic analysis metrics"
          badge={sampleCount > 0 ? `Recent sample: ${sampleCount} of ${historyTotal}` : undefined}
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

      {/* 2. Start an Investigation Action Strip */}
      <motion.div
        variants={staggerFadeUp}
        custom={1}
        className={`card p-4 sm:p-5 transition-colors ${
          dragOver ? 'border-accent bg-accent-dim' : ''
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
          <div className="space-y-1">
            <p className="text-sm font-semibold text-text-1">Start an investigation</p>
            <p className="text-xs text-text-2">
              Drop an image, video, audio recording, or scanned document anywhere on this workspace — or select a forensic pipeline directly.
            </p>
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

      {/* 3. Primary Factual KPI Row */}
      <motion.div variants={staggerFadeUp} custom={2} className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3.5">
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

        <div className="card p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between mb-2">
            <span className="label-tag">Flagged for review</span>
            <ShieldAlert size={14} className="text-risk-critical" />
          </div>
          <p className="font-mono text-2xl font-semibold text-risk-critical tabular-nums">
            <AnimatedNumber value={riskCounts.critical} />
          </p>
          <p className="text-[11px] text-text-3 mt-1">Risk &gt; 70% (of {sampleCount} sampled)</p>
        </div>

        <div className="card p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between mb-2">
            <span className="label-tag">Inconclusive</span>
            <AlertTriangle size={14} className="text-risk-caution" />
          </div>
          <p className="font-mono text-2xl font-semibold text-risk-caution tabular-nums">
            <AnimatedNumber value={riskCounts.caution} />
          </p>
          <p className="text-[11px] text-text-3 mt-1">40–70% risk (needs review)</p>
        </div>

        <div className="card p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between mb-2">
            <span className="label-tag">Low-risk analyses</span>
            <CheckCircle2 size={14} className="text-risk-clear" />
          </div>
          <p className="font-mono text-2xl font-semibold text-risk-clear tabular-nums">
            <AnimatedNumber value={riskCounts.clear} />
          </p>
          <p className="text-[11px] text-text-3 mt-1">Risk &le; 40% (not proof of origin)</p>
        </div>

        <div className="card p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between mb-2">
            <span className="label-tag">Avg processing time</span>
            <Timer size={14} className="text-accent" />
          </div>
          <p className="font-mono text-2xl font-semibold text-text-1 tabular-nums">
            {avgProcessingSec !== null ? (
              <AnimatedNumber value={avgProcessingSec} decimals={1} suffix="s" />
            ) : (
              '—'
            )}
          </p>
          <p className="text-[11px] text-text-3 mt-1">
            {timedSamples.length > 0 ? `Sample: n=${timedSamples.length} · ${pipelineValue}` : `Pipeline: ${pipelineValue}`}
          </p>
        </div>
      </motion.div>

      {/* 4. Priority Review Queue */}
      <motion.div variants={staggerFadeUp} custom={3} className="card overflow-hidden !p-0">
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-border-dim bg-bg-inset/40">
          <div className="flex items-center gap-2">
            <ShieldAlert size={15} className="text-risk-critical" />
            <div>
              <span className="text-xs font-semibold text-text-1 block">Priority Review Queue</span>
              <span className="text-[11px] text-text-3">
                Flagged and inconclusive cases requiring human assessment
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
            No flagged or inconclusive cases in the current sample ({sampleCount} records checked).
          </div>
        ) : (
          <div className="table-scroll scroll-fade-x">
            <table className="w-full text-sm min-w-[680px]">
              <thead>
                <tr className="text-left text-text-3 text-[11px] bg-bg-inset/60 border-b border-border-dim">
                  <th className="px-5 py-2.5 font-semibold uppercase tracking-wider">Case ID</th>
                  <th className="px-4 py-2.5 font-semibold uppercase tracking-wider">Media</th>
                  <th className="px-4 py-2.5 font-semibold uppercase tracking-wider">File</th>
                  <th className="px-4 py-2.5 font-semibold uppercase tracking-wider">Result</th>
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
                      <td className="px-5 py-3 text-right">
                        <button
                          type="button"
                          onClick={() => navigate('/history')}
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

      {/* 5. Recent Investigations Table */}
      {recentScans.length > 0 && (
        <motion.div variants={staggerFadeUp} custom={4} className="card overflow-hidden !p-0">
          <div className="flex items-center justify-between px-5 py-3.5 border-b border-border-dim">
            <div className="flex items-center gap-2">
              <Clock size={14} className="text-accent" />
              <span className="text-xs font-semibold text-text-1">Recent Investigations</span>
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
                      onClick={() => navigate('/history')}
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

      {/* 6. Supporting Analytics: Mean Risk Score + Trend + Distribution */}
      <motion.div variants={staggerFadeUp} custom={5} className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-3 card flex flex-col items-center justify-center p-5">
          <RiskGauge
            percentage={avgRisk}
            size={148}
            label="Mean Risk"
            sublabel="Average model risk score across sampled cases — not a verified authenticity rate."
          />
        </div>
        <div className="lg:col-span-6">
          <RiskTrendChart history={history} />
        </div>
        <div className="lg:col-span-3">
          <RiskDistributionChart counts={riskCounts} total={historyTotal} sampleSize={sampleCount} />
        </div>
      </motion.div>

      {/* Pipeline Transparency Footnote */}
      <div className="flex items-center justify-between flex-wrap gap-2 px-1 text-[11px] text-text-3">
        <span className="inline-flex items-center gap-1.5">
          <Info size={12} />
          Summary statistics reflect the most recent {sampleCount} fetched analyses ({historyTotal} total in database).
        </span>
        <Link to="/system" className="inline-flex items-center gap-1 font-mono text-text-2 hover:text-text-1">
          <Cpu size={12} />
          Active Pipeline: {pipelineValue}
        </Link>
      </div>
    </motion.div>
  );
}
