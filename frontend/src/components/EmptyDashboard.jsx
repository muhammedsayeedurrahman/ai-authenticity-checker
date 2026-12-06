import React, { useRef, useCallback, useState } from 'react';
import { motion } from 'framer-motion';
import {
  Upload,
  Cpu,
  FileCheck2,
  ArrowRight,
  Image,
  Mic,
  Film,
  FileSearch,
  Layers,
  Scale,
} from 'lucide-react';
import { Link, useNavigate } from 'react-router-dom';
import { staggerFadeUp } from '../utils/animations';
import { detectMediaRoute } from '../utils/format';
import useForensicStore from '../store/useForensicStore';

const MODALITY_LINKS = [
  { to: '/image',      label: 'Image Forensics',  icon: Image },
  { to: '/video',      label: 'Video Deepfake',   icon: Film },
  { to: '/audio',      label: 'Audio Biometrics', icon: Mic },
  { to: '/document',   label: 'Document ELA',     icon: FileSearch },
  { to: '/multimodal', label: 'Multimodal',       icon: Layers },
];

export default function EmptyDashboard() {
  const navigate = useNavigate();
  const { setPendingFile, systemStatus, isStatusLoading } = useForensicStore();
  const fileInputRef = useRef(null);
  const [dragOver, setDragOver] = useState(false);

  const hasStatus = Array.isArray(systemStatus?.loaded_models);
  const loadedCount = hasStatus ? systemStatus.loaded_models.length : null;
  const statusLabel = isStatusLoading
    ? 'Checking pipeline status…'
    : loadedCount === null
      ? 'Pipeline status unknown'
      : loadedCount > 0
        ? `System available · ${loadedCount} forensic model${loadedCount !== 1 ? 's' : ''} loaded`
        : 'Pipeline unavailable';

  const routeFile = useCallback((file) => {
    if (!file) return;
    setPendingFile(file);
    navigate(detectMediaRoute(file));
  }, [navigate, setPendingFile]);

  const handleFile = useCallback((e) => {
    routeFile(e.target.files?.[0]);
  }, [routeFile]);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    setDragOver(false);
    routeFile(e.dataTransfer?.files?.[0]);
  }, [routeFile]);

  return (
    <motion.div
      initial="hidden"
      animate="visible"
      className="max-w-4xl mx-auto py-8 px-2 space-y-6"
      onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
      onDragLeave={() => setDragOver(false)}
      onDrop={handleDrop}
    >
      {/* Header */}
      <motion.div variants={staggerFadeUp} custom={0} className="space-y-2">
        <div className="inline-flex items-center gap-2 px-2.5 py-1 rounded bg-bg-inset border border-border-dim text-xs font-mono text-text-2">
          <span
            className={`w-2 h-2 rounded-full ${
              loadedCount && loadedCount > 0 ? 'bg-risk-clear' : 'bg-risk-caution'
            }`}
          />
          {statusLabel}
        </div>
        <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-text-1">
          Start an investigation
        </h1>
        <p className="text-sm text-text-2 max-w-2xl leading-relaxed">
          Upload an image, video, audio recording, or scanned document for forensic analysis. ProofyX scores each modality, surfaces visual or spectral evidence, and records an auditable trail.
        </p>
      </motion.div>

      {/* Primary Upload Surface */}
      <motion.div
        variants={staggerFadeUp}
        custom={1}
        onClick={() => fileInputRef.current?.click()}
        className={`card relative cursor-pointer border border-dashed text-center py-10 px-6 transition-colors ${
          dragOver ? 'border-accent bg-accent-dim' : 'border-border-mid hover:border-accent/60'
        }`}
      >
        <span className="hud-corner top-3 left-3 border-t-2 border-l-2 rounded-tl" aria-hidden="true" />
        <span className="hud-corner top-3 right-3 border-t-2 border-r-2 rounded-tr" aria-hidden="true" />
        <span className="hud-corner bottom-3 left-3 border-b-2 border-l-2 rounded-bl" aria-hidden="true" />
        <span className="hud-corner bottom-3 right-3 border-b-2 border-r-2 rounded-br" aria-hidden="true" />

        <input
          ref={fileInputRef}
          type="file"
          accept="image/*,video/*,audio/*"
          onChange={handleFile}
          className="hidden"
          aria-label="Upload media file"
        />

        <div className="w-11 h-11 rounded-lg bg-bg-inset border border-border-dim text-accent flex items-center justify-center mx-auto mb-3">
          <Upload size={20} />
        </div>
        <p className="text-sm font-semibold text-text-1">
          Drop evidence file here or browse from device
        </p>
        <p className="text-xs font-mono text-text-3 mt-1 mb-5">
          JPG · PNG · WEBP · MP4 · MOV · WAV · MP3 · FLAC
        </p>

        <div className="flex flex-wrap items-center justify-center gap-2.5">
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              fileInputRef.current?.click();
            }}
            className="btn-primary text-xs"
          >
            New Analysis
            <ArrowRight size={14} />
          </button>
          <Link
            to="/legal"
            onClick={(e) => e.stopPropagation()}
            className="btn-ghost text-xs"
          >
            <Scale size={14} />
            Open Legal Intelligence
          </Link>
        </div>
      </motion.div>

      {/* Modality Launchers */}
      <motion.div variants={staggerFadeUp} custom={2} className="grid grid-cols-2 sm:grid-cols-5 gap-2.5">
        {MODALITY_LINKS.map(({ to, label, icon: Icon }) => (
          <Link
            key={to}
            to={to}
            className="card card-hover p-3.5 flex flex-col items-start gap-2 no-underline"
          >
            <Icon size={16} className="text-accent" />
            <span className="text-xs font-semibold text-text-1">{label}</span>
          </Link>
        ))}
      </motion.div>

      {/* 3-Step Forensic Workflow */}
      <motion.div variants={staggerFadeUp} custom={3} className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        {[
          {
            icon: Upload,
            step: '01',
            title: 'Ingest Evidence',
            desc: 'Submit media files directly; cryptographic SHA-256 hashes and metadata are captured on ingestion.',
          },
          {
            icon: Cpu,
            step: '02',
            title: 'Multi-Model Inspection',
            desc: 'Active image, audio, temporal, and forensic models score manipulation cues independently.',
          },
          {
            icon: FileCheck2,
            step: '03',
            title: 'Review & Document',
            desc: 'Inspect per-model evidence, cross-check legal intelligence, and prepare structured complaint worksheets.',
          },
        ].map(({ icon: Icon, step, title, desc }) => (
          <div key={step} className="card p-4 space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-mono text-[11px] font-semibold text-text-3">{step}</span>
              <Icon size={15} className="text-accent" />
            </div>
            <p className="text-sm font-semibold text-text-1">{title}</p>
            <p className="text-xs text-text-2 leading-relaxed">{desc}</p>
          </div>
        ))}
      </motion.div>
    </motion.div>
  );
}
