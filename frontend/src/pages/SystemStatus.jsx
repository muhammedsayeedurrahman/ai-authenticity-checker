import React from 'react';
import { CheckCircle, XCircle, Cpu, Zap, Layers, Info, RefreshCw, Activity } from 'lucide-react';
import PageHeader from '../components/PageHeader';
import useForensicStore from '../store/useForensicStore';

export default function SystemStatus() {
  const { systemStatus, isStatusLoading, statusError, fetchStatus } = useForensicStore();
  const hasModels = Array.isArray(systemStatus?.loaded_models);
  const loadedModels = hasModels ? systemStatus.loaded_models : [];
  const missingModels = Array.isArray(systemStatus?.missing_models) ? systemStatus.missing_models : [];

  const statusBadge = isStatusLoading
    ? 'Checking…'
    : hasModels
      ? `${loadedModels.length} Active`
      : 'Unknown';

  return (
    <div className="space-y-6 pb-8">
      <PageHeader
        icon={Activity}
        title="System Status"
        subtitle="ML inference pipeline availability, active weights, and runtime configuration"
        badge={statusBadge}
        actions={
          <button
            onClick={fetchStatus}
            disabled={isStatusLoading}
            className="btn-ghost text-xs"
          >
            <RefreshCw size={13} className={isStatusLoading ? 'animate-spin' : ''} />
            {isStatusLoading ? 'Syncing…' : 'Refresh'}
          </button>
        }
      />

      {statusError && (
        <div
          role="alert"
          className="p-3.5 rounded-lg text-sm font-medium bg-risk-criticalDim text-risk-critical border border-[rgba(220,38,38,0.28)]"
        >
          System Offline or Unreachable: {statusError}
        </div>
      )}

      {/* Hardware & Runtime */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {[
          {
            icon: Cpu,
            title: 'Compute Device',
            value: isStatusLoading ? 'Loading…' : (systemStatus?.device || 'Unknown'),
          },
          {
            icon: Zap,
            title: 'Fast Mode (CorefakeNet)',
            value: isStatusLoading ? 'Loading…' : (systemStatus?.corefakenet_available ? 'ONLINE' : 'OFFLINE'),
            ok: isStatusLoading ? undefined : systemStatus?.corefakenet_available,
          },
          {
            icon: Layers,
            title: 'Fusion Engine',
            value: isStatusLoading ? 'Loading…' : (systemStatus?.fusion_mlp_available ? 'LEARNED' : 'HEURISTIC'),
            ok: isStatusLoading ? undefined : systemStatus?.fusion_mlp_available,
          },
        ].map(({ icon: Icon, title, value, ok }) => (
          <div key={title} className="card flex items-center justify-between gap-4">
            <div>
              <span className="label-tag block mb-2">{title}</span>
              {ok !== undefined ? (
                <span
                  className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded text-xs font-mono font-semibold border ${
                    ok
                      ? 'bg-risk-clearDim text-risk-clear border-[rgba(5,150,105,0.24)]'
                      : 'bg-risk-cautionDim text-risk-caution border-[rgba(217,119,6,0.26)]'
                  }`}
                >
                  <span className={`w-1.5 h-1.5 rounded-full ${ok ? 'bg-risk-clear' : 'bg-risk-caution'}`} />
                  {value}
                </span>
              ) : (
                <p className="font-mono text-lg font-semibold uppercase text-text-1">
                  {value}
                </p>
              )}
            </div>
            <div className="w-10 h-10 rounded-lg bg-bg-inset border border-border-dim text-accent flex items-center justify-center flex-shrink-0">
              <Icon size={18} />
            </div>
          </div>
        ))}
      </div>

      {/* Model Registry */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        <div className="card">
          <div className="flex items-center justify-between mb-4">
            <p className="label-tag">Loaded Models</p>
            <span className="px-2 py-0.5 rounded text-[11px] font-mono font-semibold bg-risk-clearDim text-risk-clear border border-[rgba(5,150,105,0.24)]">
              {loadedModels.length} Active
            </span>
          </div>
          <div className="space-y-2">
            {loadedModels.length === 0 ? (
              <p className="text-xs text-text-3">No active models detected.</p>
            ) : (
              loadedModels.map((model) => (
                <div
                  key={model}
                  className="flex justify-between items-center px-3 py-2 rounded-md bg-bg-inset border border-border-dim"
                >
                  <div className="flex items-center gap-2">
                    <span className="w-1.5 h-1.5 rounded-full bg-risk-clear" />
                    <span className="text-xs font-mono font-medium text-text-1">{model}</span>
                  </div>
                  <CheckCircle size={14} className="text-risk-clear" />
                </div>
              ))
            )}
          </div>
        </div>

        <div className="card">
          <div className="flex items-center justify-between mb-4">
            <p className="label-tag">Unloaded / Optional Weights</p>
            <span className="px-2 py-0.5 rounded text-[11px] font-mono font-medium bg-bg-inset text-text-2 border border-border-dim">
              {missingModels.length} Skipped
            </span>
          </div>
          <div className="space-y-2">
            {missingModels.length === 0 ? (
              <p className="text-xs text-text-3">All registered models operational.</p>
            ) : (
              missingModels.map((model, idx) => (
                <div
                  key={`${model}-${idx}`}
                  className="flex justify-between items-center px-3 py-2 rounded-md bg-bg-inset/60 border border-border-dim"
                >
                  <span className="text-xs font-mono text-text-2">{model}</span>
                  <XCircle size={14} className="text-text-3" />
                </div>
              ))
            )}
          </div>
        </div>
      </div>

      {/* API Configuration */}
      <div className="card">
        <div className="flex items-center gap-2 mb-4">
          <Info size={14} className="text-accent" />
          <span className="label-tag">API Configuration</span>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3.5">
          {[
            { label: 'API Base URL', value: import.meta.env.VITE_API_URL || '/api/v1', mono: true },
            { label: 'Version', value: import.meta.env.VITE_APP_VERSION || '2.0.0', mono: true },
            {
              label: 'Registered Models',
              value: hasModels ? String(systemStatus?.total || loadedModels.length + missingModels.length) : 'Unknown',
              mono: true,
            },
          ].map(({ label, value, mono }) => (
            <div key={label} className="inset-panel px-3.5 py-2.5 flex flex-col gap-1">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-text-3">{label}</span>
              <span className={`text-xs font-semibold ${mono ? 'font-mono text-text-1' : 'text-text-1'}`}>
                {value}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
