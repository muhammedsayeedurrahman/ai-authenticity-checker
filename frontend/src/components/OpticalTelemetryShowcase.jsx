import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { AlertTriangle, CheckCircle2, Play, Pause, Eye, ArrowRight } from 'lucide-react';

// Deterministic 64-frame illustrative signal series with two highlighted critical anomaly bands
const FRAME_COUNT = 64;
const CRITICAL_BANDS = [
  { start: 22, end: 31 },
  { start: 44, end: 52 },
];

function isCriticalFrame(idx) {
  return CRITICAL_BANDS.some((b) => idx >= b.start && idx <= b.end);
}

const FRAME_SERIES = Array.from({ length: FRAME_COUNT }, (_, i) => {
  const critical = isCriticalFrame(i);
  const wave = Math.abs(Math.sin(i * 0.43) * 0.5 + Math.cos(i * 0.91) * 0.3);
  const height = critical
    ? Math.round(58 + ((i * 17) % 36))
    : Math.round(16 + wave * 42);
  return { idx: i, height, critical };
});

function computeSignalsForFrame(frameIdx) {
  const crit = isCriticalFrame(frameIdx);
  const phase = Math.sin(frameIdx * 0.35);
  if (crit) {
    const trust = Math.max(11, Math.min(24, Math.round(16 + phase * 4)));
    return {
      critical: true,
      trustScore: trust,
      bars: [
        { name: 'Texture', value: Math.round(78 + phase * 6), tone: 'copper' },
        { name: 'Frequency', value: Math.round(64 + phase * 8), tone: 'copper' },
        { name: 'Artifact', value: Math.round(82 - phase * 5), tone: 'ivory' },
        { name: 'ViT', value: Math.round(71 + phase * 7), tone: 'ivory' },
        { name: 'CLIP', value: Math.round(68 - phase * 6), tone: 'ivory' },
      ],
    };
  }
  const trust = Math.max(78, Math.min(94, Math.round(86 + phase * 5)));
  return {
    critical: false,
    trustScore: trust,
    bars: [
      { name: 'Texture', value: Math.round(18 + Math.abs(phase) * 9), tone: 'copper' },
      { name: 'Frequency', value: Math.round(24 + Math.abs(phase) * 11), tone: 'copper' },
      { name: 'Artifact', value: Math.round(14 + Math.abs(phase) * 8), tone: 'ivory' },
      { name: 'ViT', value: Math.round(19 + Math.abs(phase) * 7), tone: 'ivory' },
      { name: 'CLIP', value: Math.round(22 + Math.abs(phase) * 8), tone: 'ivory' },
    ],
  };
}

/**
 * Interactive ProofyX Optical Telemetry Console Showcase
 * Modeled after the obsidian-carbon, rose-copper & crimson telemetry cockpit theme.
 */
export default function OpticalTelemetryShowcase() {
  const [frameIdx, setFrameIdx] = useState(26);
  const [playing, setPlaying] = useState(true);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [isVisible, setIsVisible] = useState(false);
  const [videoFailed, setVideoFailed] = useState(false);
  const sectionRef = useRef(null);
  const scannerVideoRef = useRef(null);

  const prefersReduced =
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  useEffect(() => {
    const el = sectionRef.current;
    if (!el || typeof IntersectionObserver === 'undefined') {
      setIsVisible(true);
      return undefined;
    }
    const observer = new IntersectionObserver(
      ([entry]) => setIsVisible(entry.isIntersecting),
      { threshold: 0.35 },
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  // Synchronize full-motion Optical Scanner video with visibility & play/pause state
  useEffect(() => {
    const video = scannerVideoRef.current;
    if (!video || prefersReduced || videoFailed) return undefined;

    if (playing && isVisible && !document.hidden) {
      if (typeof video.play === 'function') {
        const p = video.play();
        if (p && typeof p.catch === 'function') p.catch(() => {});
      }
    } else if (typeof video.pause === 'function') {
      video.pause();
    }

    const onVisibility = () => {
      if (document.hidden && typeof video.pause === 'function') {
        video.pause();
      } else if (!document.hidden && playing && isVisible && typeof video.play === 'function') {
        const p = video.play();
        if (p && typeof p.catch === 'function') p.catch(() => {});
      }
    };
    document.addEventListener('visibilitychange', onVisibility);
    return () => document.removeEventListener('visibilitychange', onVisibility);
  }, [playing, isVisible, prefersReduced, videoFailed]);

  useEffect(() => {
    if (!playing || !isVisible || prefersReduced || typeof window === 'undefined') return undefined;

    const timer = window.setInterval(() => {
      if (!document.hidden) {
        setFrameIdx((prev) => (prev + 1) % FRAME_COUNT);
      }
    }, 260);

    return () => window.clearInterval(timer);
  }, [playing, isVisible, prefersReduced]);

  const telemetry = useMemo(() => computeSignalsForFrame(frameIdx), [frameIdx]);

  // SVG Radial Gauge geometry
  const radius = 34;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference * (1 - telemetry.trustScore / 100);

  return (
    <section
      ref={sectionRef}
      id="optical-telemetry"
      className="bg-[#0B0A0A] py-20 border-b border-[#F3EDE6]/[0.08]"
    >
      <div className="lp-container space-y-8">
        {/* Section Heading */}
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
          <div className="max-w-2xl space-y-2.5">
            <h2 className="t-h2 text-[#F3EDE6]">
              Inspect every frame, frequency band, and neural signal.
            </h2>
            <p className="text-sm text-[#9B938C] leading-relaxed">
              Scrub the illustrative frame timeline below to observe how ProofyX surfaces localized spatial anomalies, per-model signal bars, and critical temporal windows.
            </p>
          </div>

          <Link to="/video" className="lp-btn-primary !py-2.5 !px-5 !text-xs flex-shrink-0">
            Launch Live Scanner
            <ArrowRight size={14} />
          </Link>
        </div>

        {/* Cockpit Outer Frame */}
        <div className="lp-hud-panel overflow-hidden">
          {/* Unmistakable Simulation Mode Disclosure (always visible on mobile & desktop) */}
          <div
            role="note"
            className="px-4 py-2 bg-[#8F2D2D]/25 border-b border-[#D45B54]/40 flex flex-wrap items-center justify-between gap-2 text-[10.5px] font-mono uppercase tracking-[0.12em] text-[#F3C6C2]"
          >
            <span className="inline-flex items-center gap-2 font-semibold">
              <AlertTriangle size={12} className="text-[#D45B54] flex-shrink-0" />
              SIMULATION MODE — ILLUSTRATIVE DATA, NOT A LIVE FORENSIC ANALYSIS.
            </span>
            <Link to="/video" className="text-[#F3EEE5] underline hover:text-[#D89A7B]">
              Run real scan →
            </Link>
          </div>

          {/* Cockpit Top Telemetry Header Bar */}
          <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-[#F3EEE5]/[0.1] bg-[#0D0D0C]">
            <div className="flex items-center gap-3">
              <span className="font-mono text-xs font-semibold tracking-[0.14em] text-[#F3EEE5]">
                ProofyX
              </span>
              <span className="text-xs text-[#7D776F]">
                AI FORENSICS
              </span>
              <span className="inline-flex items-center gap-1.5 text-[11px] font-mono uppercase tracking-wider px-2 py-0.5 rounded bg-[#1A1918] border border-[#F3EEE5]/10 text-[#A39E95]">
                Illustrative Telemetry
              </span>
            </div>

            <div className="flex items-center gap-3 text-[11px] font-mono text-[#A39E95]">
              <button
                type="button"
                onClick={() => setShowHeatmap((v) => !v)}
                className={`inline-flex items-center gap-1.5 px-3 py-2 md:px-2.5 md:py-1 rounded border text-[11px] transition-colors ${
                  showHeatmap
                    ? 'bg-[#D89A7B]/15 border-[#D89A7B]/50 text-[#F3EEE5]'
                    : 'bg-[#141413] border-[#F3EEE5]/12 text-[#9E9990] hover:text-[#F3EEE5]'
                }`}
              >
                <Eye size={12} />
                {showHeatmap ? 'Heatmap On' : 'Heatmap Off'}
              </button>

              <button
                type="button"
                onClick={() => setPlaying((v) => !v)}
                className="inline-flex items-center gap-1.5 px-3 py-2 md:px-2.5 md:py-1 rounded bg-[#141413] border border-[#F3EEE5]/12 hover:border-[#D89A7B]/50 text-[#F3EEE5] text-[11px] transition-colors"
                aria-label={playing ? 'Pause telemetry scrub' : 'Play telemetry scrub'}
              >
                {playing ? <Pause size={12} /> : <Play size={12} />}
                {playing ? 'Live Scrub' : 'Paused'}
              </button>

              <span className="hidden md:inline-block tabular-nums text-[#7D776F]">
                FRAME {String(frameIdx + 1).padStart(2, '0')}/{FRAME_COUNT}
              </span>
            </div>
          </div>

          {/* Cockpit Main Grid */}
          <div className="p-4 grid grid-cols-1 lg:grid-cols-12 gap-4">
            {/* Left: OPTICAL SCANNER Viewport */}
            <div className="lg:col-span-7 rounded-lg border border-[#F3EEE5]/[0.1] bg-[#090908] flex flex-col overflow-hidden">
              <div className="flex items-center justify-between px-3.5 py-2 border-b border-[#F3EEE5]/[0.08] text-xs text-[#A39E95]">
                <span>OPTICAL SCANNER</span>
                <span className="text-[#D89A7B]">TELEMETRY ···</span>
              </div>

              <div className="relative flex-1 min-h-[270px] sm:min-h-[320px] lp-oxford-grid flex items-center justify-center overflow-hidden p-5">
                {/* Full-Motion Optical Forensic Console Video (synced to play/pause & timeline scrub) */}
                <img
                  src="/forensic-core-poster.jpg?v=2"
                  alt="ProofyX Optical Forensic Console target frame"
                  className="absolute inset-0 w-full h-full object-cover opacity-70"
                  style={{ filter: 'saturate(0.75) sepia(0.12) contrast(1.12)' }}
                />
                {!prefersReduced && !videoFailed && isVisible && (
                  <video
                    ref={scannerVideoRef}
                    src="/forensic-core-hero.mp4?v=2"
                    poster="/forensic-core-poster.jpg?v=2"
                    muted
                    loop
                    playsInline
                    preload="metadata"
                    onError={() => setVideoFailed(true)}
                    className="absolute inset-0 w-full h-full object-cover opacity-85"
                    style={{ filter: 'saturate(0.78) sepia(0.10) contrast(1.10)' }}
                    aria-label="ProofyX Optical Scanner full-motion forensic sequence"
                  />
                )}
                <div
                  aria-hidden="true"
                  className="absolute inset-0"
                  style={{
                    background:
                      'radial-gradient(circle at 50% 50%, rgba(8,8,8,0.12) 0%, rgba(8,8,8,0.82) 85%)',
                  }}
                />

                {/* Animated Saliency Heatmap Overlay when in critical band */}
                {showHeatmap && (
                  <div
                    aria-hidden="true"
                    className="pointer-events-none absolute inset-0 transition-opacity duration-300"
                    style={{
                      opacity: telemetry.critical ? 0.85 : 0.25,
                      background: telemetry.critical
                        ? 'radial-gradient(circle 95px at 44% 46%, rgba(255, 198, 92, 0.55) 0%, rgba(212, 91, 84, 0.42) 45%, transparent 75%), radial-gradient(circle 75px at 59% 54%, rgba(216, 154, 123, 0.45) 0%, transparent 70%)'
                        : 'radial-gradient(circle 90px at 50% 50%, rgba(216, 154, 123, 0.18) 0%, transparent 70%)',
                      mixBlendMode: 'screen',
                    }}
                  />
                )}

                {/* Precision Outer Viewfinder Reticle Box */}
                <div className="relative z-10 w-[220px] sm:w-[270px] h-[190px] sm:h-[225px] border border-[#D89A7B]/45">
                  {/* Corner Brackets */}
                  <span className="absolute -top-[1px] -left-[1px] w-4 h-4 border-t-2 border-l-2 border-[#F3EEE5]" />
                  <span className="absolute -top-[1px] -right-[1px] w-4 h-4 border-t-2 border-r-2 border-[#F3EEE5]" />
                  <span className="absolute -bottom-[1px] -left-[1px] w-4 h-4 border-b-2 border-l-2 border-[#F3EEE5]" />
                  <span className="absolute -bottom-[1px] -right-[1px] w-4 h-4 border-b-2 border-r-2 border-[#F3EEE5]" />

                  {/* Inner Target Box */}
                  <div className="absolute inset-8 border border-[#D89A7B]/55">
                    <span className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-3 h-px bg-[#F3EEE5]/80" />
                    <span className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 h-3 w-px bg-[#F3EEE5]/80" />
                  </div>

                  {/* Animated Horizontal Laser Scan Line */}
                  <div className="lp-scan-laser absolute inset-x-0 top-0 h-10 pointer-events-none" />

                  {/* Side Reticle Nodes */}
                  <span className="absolute top-1/2 -left-1.5 -translate-y-1/2 w-2.5 h-2.5 rounded-full border border-[#D89A7B] bg-[#080808]" />
                  <span className="absolute top-1/2 -right-1.5 -translate-y-1/2 w-2.5 h-2.5 rounded-full border border-[#D89A7B] bg-[#080808]" />
                </div>

                {/* Telemetry Callout Labels */}
                <div className="hidden sm:flex flex-col gap-5 absolute left-4 top-1/2 -translate-y-1/2 text-[11px] font-mono text-[#A39E95] z-10">
                  <div>
                    <div className="text-[#D89A7B]">ROI_SPATIAL</div>
                    <div className="text-[#8C877F]">FFT · RESIDUAL</div>
                  </div>
                  <div>
                    <div className="text-[#F3EEE5]">HASH LOCK</div>
                    <div className="text-[#8C877F]">SHA-256</div>
                  </div>
                </div>

                <div className="hidden sm:flex flex-col gap-5 absolute right-4 top-1/2 -translate-y-1/2 text-right text-[11px] font-mono text-[#A39E95] z-10">
                  <div>
                    <div className="text-[#D89A7B]">OPTICAL ZOOM</div>
                    <div className="text-[#8C877F]">1080P NATIVE</div>
                  </div>
                  <div>
                    <div className="text-[#F3EEE5]">DELTA SCAN</div>
                    <div className="text-[#8C877F]">{telemetry.critical ? 'SPIKE' : 'NOMINAL'}</div>
                  </div>
                </div>
              </div>
            </div>

            {/* Right: TRUST SCORE + NEURAL SIGNAL BARS */}
            <div className="lg:col-span-5 flex flex-col gap-4">
              {/* Top Right: TRUST SCORE Panel */}
              <div className="rounded-lg border border-[#F3EEE5]/[0.1] bg-[#0E0E0D] p-4 space-y-3">
                <div className="flex items-center justify-between text-xs text-[#A39E95]">
                  <span>TRUST SCORE</span>
                  <span className="text-[#8C877F]">···</span>
                </div>

                <div className="flex items-center gap-4">
                  {/* Radial Ring */}
                  <div className="relative w-20 h-20 flex-shrink-0 flex items-center justify-center">
                    <svg className="w-20 h-20 -rotate-90" viewBox="0 0 84 84">
                      <circle
                        cx="42"
                        cy="42"
                        r={radius}
                        fill={telemetry.critical ? 'rgba(143,45,45,0.22)' : 'rgba(95,163,130,0.12)'}
                        stroke="rgba(243,238,229,0.10)"
                        strokeWidth="6"
                      />
                      <circle
                        cx="42"
                        cy="42"
                        r={radius}
                        fill="none"
                        stroke={telemetry.critical ? '#D89A7B' : '#5FA382'}
                        strokeWidth="6"
                        strokeLinecap="round"
                        strokeDasharray={circumference}
                        strokeDashoffset={dashOffset}
                        style={{ transition: 'stroke-dashoffset 0.24s cubic-bezier(0.16, 1, 0.3, 1), stroke 0.24s ease' }}
                      />
                    </svg>
                    <span className="absolute font-mono text-lg font-semibold text-[#F3EEE5] tabular-nums">
                      {telemetry.trustScore}%
                    </span>
                  </div>

                  {/* Status Banner */}
                  <div
                    className={`flex-1 px-3.5 py-3 rounded-md border flex items-center justify-center gap-2 text-xs transition-colors ${
                      telemetry.critical
                        ? 'bg-[#8F2D2D]/25 border-[#D45B54]/55 text-[#F3C6C2]'
                        : 'bg-[#18261F]/70 border-[#5FA382]/45 text-[#BCE3CF]'
                    }`}
                  >
                    {telemetry.critical ? (
                      <>
                        <AlertTriangle size={14} className="text-[#D45B54] flex-shrink-0" />
                        <span>ANOMALY DETECTED</span>
                      </>
                    ) : (
                      <>
                        <CheckCircle2 size={14} className="text-[#5FA382] flex-shrink-0" />
                        <span>WITHIN BASELINE</span>
                      </>
                    )}
                  </div>
                </div>
              </div>

              {/* Bottom Right: NEURAL SIGNAL BARS */}
              <div className="flex-1 rounded-lg border border-[#F3EEE5]/[0.1] bg-[#0E0E0D] p-4 flex flex-col justify-between gap-4">
                <div className="flex items-center justify-between text-xs text-[#A39E95]">
                  <span>NEURAL SIGNAL BARS</span>
                  <span className="text-[#D89A7B]">TELEMETRY ···</span>
                </div>

                <div className="space-y-3">
                  {telemetry.bars.map((bar) => (
                    <div key={bar.name} className="space-y-1">
                      <div className="flex items-center justify-between gap-3 text-xs">
                        <span className="w-20 text-[#C9C3B9] font-medium">{bar.name}</span>
                        <div className="flex-1">
                          <div className="h-2 rounded-full bg-[#1C1B1A] overflow-hidden border border-[#F3EEE5]/[0.06]">
                            <div
                              className="w-full h-full rounded-full origin-left will-change-transform transition-transform duration-[240ms] ease-[cubic-bezier(0.16,1,0.3,1)]"
                              style={{
                                transform: `scaleX(${Math.max(0, Math.min(1, bar.value / 100))})`,
                                background:
                                  bar.tone === 'copper'
                                    ? 'linear-gradient(90deg, #C97F62 0%, #E7B49A 100%)'
                                    : 'linear-gradient(90deg, #CFC6B7 0%, #F3EEE5 100%)',
                              }}
                            />
                          </div>
                          {/* Graduated micro-ruler ticks directly under bar */}
                          <div className="h-1.5 mt-0.5 lp-telemetry-ruler opacity-60" />
                        </div>
                        <span className="w-9 text-right font-mono text-[11px] text-[#A39E95] tabular-nums">
                          {bar.value}%
                        </span>
                      </div>
                    </div>
                  ))}
                </div>

                <div className="pt-2.5 border-t border-[#F3EEE5]/[0.08] grid grid-cols-3 gap-2 text-[11px] font-mono">
                  <div>
                    <div className="text-[#8C877F]">PIPELINE</div>
                    <div className="text-[#F3EEE5]">MULTIMODAL</div>
                  </div>
                  <div>
                    <div className="text-[#8C877F]">DIGEST</div>
                    <div className="text-[#F3EEE5]">SHA-256</div>
                  </div>
                  <div className="text-right">
                    <div className="text-[#8C877F]">RETENTION</div>
                    <div className="text-[#D89A7B]">ZERO DISK</div>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Bottom Full-Width: FRAME TIMELINE SCRUBBER */}
          <div className="px-4 pb-4">
            <div className="rounded-lg border border-[#F3EEE5]/[0.1] bg-[#0B0B0A] p-3.5 space-y-2.5">
              <div className="flex items-center justify-between text-xs text-[#A39E95]">
                <span>FRAME TIMELINE SCRUBBER</span>
                <div className="flex items-center gap-3">
                  <span className="inline-flex items-center gap-1.5 text-[#D45B54]">
                    <span className="w-2 h-2 rounded-sm bg-[#8F2D2D] border border-[#D45B54]/60" />
                    critical window
                  </span>
                  <span className="hidden sm:inline text-[#8C877F]">Click any frame to inspect</span>
                </div>
              </div>

              <div className="relative h-16 flex items-end gap-[3px] px-1 pt-2 overflow-hidden">
                {/* Highlighted Crimson Critical Bands */}
                {CRITICAL_BANDS.map((band, bIdx) => {
                  const leftPct = (band.start / FRAME_COUNT) * 100;
                  const widthPct = ((band.end - band.start + 1) / FRAME_COUNT) * 100;
                  return (
                    <div
                      key={bIdx}
                      aria-hidden="true"
                      className="pointer-events-none absolute inset-y-0 bg-[#8F2D2D]/30 border-x border-[#D45B54]/35"
                      style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                    >
                      <span className="absolute top-0.5 left-1 text-[11px] font-mono uppercase text-[#E58A84]">
                        critical
                      </span>
                    </div>
                  );
                })}

                {/* Clickable Vertical Signal Ticks */}
                {FRAME_SERIES.map((f) => {
                  const isCurrent = f.idx === frameIdx;
                  return (
                    <button
                      key={f.idx}
                      type="button"
                      onClick={() => {
                        setPlaying(false);
                        setFrameIdx(f.idx);
                        const v = scannerVideoRef.current;
                        if (v && Number.isFinite(v.duration) && v.duration > 0) {
                          try {
                            v.currentTime = (f.idx / FRAME_COUNT) * v.duration;
                          } catch {
                            // Ignore transient seek errors
                          }
                        }
                      }}
                      aria-label={`Inspect frame ${f.idx + 1}`}
                      className="relative z-10 flex-1 h-full flex items-end justify-center group focus:outline-none"
                    >
                      <span
                        className="w-[2px] rounded-t-full transition-colors"
                        style={{
                          height: `${f.height}%`,
                          backgroundColor: isCurrent
                            ? '#F3EEE5'
                            : f.critical
                              ? '#D47B6A'
                              : 'rgba(216, 154, 123, 0.45)',
                        }}
                      />
                    </button>
                  );
                })}

                {/* Active Scrubber Playhead */}
                <div
                  aria-hidden="true"
                  className="pointer-events-none absolute inset-y-0 z-20 w-[1.5px] bg-[#F3EEE5] transition-[left] duration-[240ms] ease-linear"
                  style={{ left: `${((frameIdx + 0.5) / FRAME_COUNT) * 100}%` }}
                >
                  <span className="absolute -top-0.5 left-1/2 -translate-x-1/2 w-2 h-2 rotate-45 bg-[#F3EEE5]" />
                </div>
              </div>

              <div className="flex items-center justify-between text-[11px] font-mono text-[#8C877F] pt-1 border-t border-[#F3EEE5]/[0.06] tabular-nums">
                <span>00:00:00</span>
                <span>00:02:15</span>
                <span>00:04:30</span>
                <span>00:06:45</span>
                <span>00:09:00</span>
                <span>00:11:15</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
