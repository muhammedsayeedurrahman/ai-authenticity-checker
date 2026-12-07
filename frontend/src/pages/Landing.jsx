import React, { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import {
  ArrowRight,
  ShieldCheck,
  Scale,
  FileCheck2,
  Image,
  Film,
  Mic,
  FileSearch,
  Layers,
  ShieldAlert,
  ChevronDown,
  Menu,
  X,
  ExternalLink,
  CheckCircle2,
  Database,
  Lock,
} from 'lucide-react';
import ProofyxMonogram from '../components/ProofyxMonogram';
import ForensicCoreVideo from '../components/ForensicCoreVideo';
import ForensicStageDeck from '../components/ForensicStageDeck';
import OpticalTelemetryShowcase from '../components/OpticalTelemetryShowcase';
import '../landing.css';

// Clean, non-overlapping 6-stage scroll intervals: 0-16, 16-32, 32-48, 48-68, 68-84, 84-100
const SCENES = [
  {
    num: '01',
    range: '0–16%',
    min: 0.0,
    max: 0.16,
    progress: 0.06,
    title: 'Media Ingestion',
    label: 'SCENE 01 · CENTRAL CONSOLE INITIALIZATION',
    desc: 'The central smoked-obsidian forensic console initializes in isolation. Cryptographic SHA-256 digests and container headers are captured before any detector executes.',
  },
  {
    num: '02',
    range: '16–32%',
    min: 0.16,
    max: 0.32,
    progress: 0.24,
    title: 'Media Decomposition',
    label: 'SCENE 02 · CHASSIS SCAN & SIGNAL LOCK',
    desc: 'A calibrated burnished-gold scan sweeps across the sealed obsidian chassis, registering image frames, video keyframes, acoustic waveforms, and document plates.',
  },
  {
    num: '03',
    range: '32–48%',
    min: 0.32,
    max: 0.48,
    progress: 0.40,
    title: 'Layer Separation',
    label: 'SCENE 03 · HARDWARE UNLOCK & DECOMPOSITION',
    desc: 'The smoked-glass enclosure unlocks and elevates in physical layers, exposing internal analysis trays alongside separated spatial, temporal, and spectral streams.',
  },
  {
    num: '04',
    range: '48–68%',
    min: 0.48,
    max: 0.68,
    progress: 0.58,
    title: 'Forensic Inspection',
    label: 'SCENE 04 · MULTIMODAL ANOMALY INSPECTION',
    desc: 'Independent neural detectors inspect pixel residuals, compression artifacts, vocoder traces, and inter-frame jumps across all separated media strata.',
  },
  {
    num: '05',
    range: '68–84%',
    min: 0.68,
    max: 0.84,
    progress: 0.76,
    title: 'Evidence Intelligence',
    label: 'SCENE 05 · CORE PROCESSOR VERIFICATION',
    desc: 'The opened console reveals the internal forensic core while a final burnished-gold scan correlates cross-modal findings into unified risk telemetry.',
  },
  {
    num: '06',
    range: '84–100%',
    min: 0.84,
    max: 1.0,
    progress: 0.94,
    title: 'Final Evidence Report',
    label: 'SCENE 06 · STRUCTURED FORENSIC DOSSIER',
    desc: 'All findings seal into a traceable forensic dossier containing per-model scores, SHA-256 hashes, timestamps, and incident-specific Indian legal references.',
  },
];

const PLATFORM_PILLARS = [
  {
    icon: ShieldCheck,
    code: '01 · WORKSPACE',
    title: 'Investigation Workspace',
    desc: 'An analytical dashboard built around a Priority Review Queue, sample-transparent telemetry, and per-model image, video, audio, and document pipelines.',
    link: '/dashboard',
    cta: 'Open Investigation Overview',
  },
  {
    icon: Scale,
    code: '02 · LEGAL INTELLIGENCE',
    title: 'Source-Grounded Legal Research',
    desc: 'Separates binding Indian statutory provisions (BNS 2023, IT Act 2000, BSA 2023 §63, IT Rules 2026) from comparative international UNODC SHERLOC databases.',
    link: '/legal',
    cta: 'Open Legal Intelligence',
  },
  {
    icon: FileCheck2,
    code: '03 · DOCUMENTATION',
    title: 'Incident-Specific Complaint Prep',
    desc: 'Classify the incident first to review potentially relevant statutory provisions, missing-facts checklists, and generate printable cybercrime.gov.in worksheets.',
    link: '/complaint',
    cta: 'Open Complaint Workbench',
  },
];

const MODALITIES = [
  {
    icon: Image,
    title: 'Image Forensics',
    engines: 'ViT · CLIP · FFT · Grad-CAM',
    desc: 'Multi-model synthetic image scoring with Grad-CAM saliency overlays and EXIF metadata inspection.',
    to: '/image',
  },
  {
    icon: Film,
    title: 'Video Deepfake Scan',
    engines: 'Keyframe Sampling · Temporal Delta',
    desc: 'Frame-by-frame risk timelines surfacing inter-frame discontinuities characteristic of face swaps.',
    to: '/video',
  },
  {
    icon: Mic,
    title: 'Audio Voice Analysis',
    engines: 'Wav2Vec2 · Spectral Analysis',
    desc: 'Acoustic classification for cloned voices and synthetic speech across WAV, MP3, and FLAC recordings.',
    to: '/audio',
  },
  {
    icon: FileSearch,
    title: 'Document Screening (Experimental)',
    engines: 'ELA · Compression · ID Checksum',
    desc: 'Classical Error Level Analysis highlighting localized edits plus Aadhaar, PAN, and Voter ID format checks.',
    to: '/document',
  },
  {
    icon: Layers,
    title: 'Multimodal Fusion',
    engines: 'Cross-Modal Aggregation',
    desc: 'Inspect separate image, video, and audio tracks from the same incident in one correlated report.',
    to: '/multimodal',
  },
  {
    icon: ShieldAlert,
    title: 'Compliance & Traceability',
    engines: 'IT Rules 2026 · SLA Monitoring',
    desc: 'Track synthetic-content disclosures, takedown clocks, and organization-scoped audit records.',
    to: '/compliance',
  },
];

const FAQS = [
  {
    q: 'Are ProofyX scores definitive legal proof that media is fake or real?',
    a: 'No. No automated detector is infallible. ProofyX provides model risk scores, confidence bands, visual/spectral evidence, and cryptographic hashes as investigative intelligence to support human and legal review.',
  },
  {
    q: 'What measured benchmarks are currently verified?',
    a: 'CorefakeNet measured 82.5% accuracy on our held-out evaluation set of 332 portraits. The upstream Wav2Vec2 voice model reports 97.9% on its own benchmark (independent ProofyX evaluation is in progress). Document ELA uses classical image forensics and is marked experimental.',
  },
  {
    q: 'How does ProofyX distinguish UNODC SHERLOC from Indian law?',
    a: 'UNODC SHERLOC case-law and legislation indexes are clearly marked as non-binding comparative international resources. Indian statutory mappings (BNS 2023, IT Act 2000, BSA 2023 §63, IT Rules 2026) are filtered by incident type as starting references for review by a qualified Indian legal professional.',
  },
  {
    q: 'Does ProofyX retain uploaded media or auto-file complaints?',
    a: 'Uploaded media is analyzed in temporary memory and removed after processing; only analysis metadata (scores, timestamps, file name, hash) is saved to workspace history. Complaint worksheets are downloaded locally for you to review and file yourself.',
  },
];

const FLUID_EASE = [0.16, 1, 0.3, 1];

export default function Landing() {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [activeScene, setActiveScene] = useState(0);
  const [activeFaq, setActiveFaq] = useState(null);

  const reducedMotion =
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const supportsInView = typeof IntersectionObserver !== 'undefined';

  const heroTrackRef = useRef(null);
  const progressRef = useRef(0.0);

  // Subtle GPU-composited scroll parallax on the 3D Forensic Core background
  useEffect(() => {
    const track = heroTrackRef.current;
    if (!track || typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return undefined;
    }

    const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (prefersReduced) return undefined;

    gsap.registerPlugin(ScrollTrigger);

    const ctx = gsap.context(() => {
      ScrollTrigger.create({
        trigger: track,
        start: 'top top',
        end: 'bottom top',
        scrub: true,
        onUpdate: (self) => {
          progressRef.current = self.progress;
        },
      });
    }, track);

    return () => ctx.revert();
  }, []);

  return (
    <div className="min-h-screen bg-[#0B0A0A] text-[#F3EDE6] font-sans antialiased selection:bg-[#D4846A]/30 selection:text-[#F3EDE6]">
      {/* ─── Floating Smoked-Glass Pill Navigation Bar ─────────── */}
      <header className="sticky top-0 z-50 pt-3 px-4 sm:px-6 pointer-events-none">
        <div className="lp-container !px-0 pointer-events-auto">
          <div className="lp-nav-shell h-14 px-4 sm:px-5 flex items-center justify-between gap-4">
            <Link to="/" className="flex items-center gap-2.5 no-underline">
              <ProofyxMonogram size={26} />
              <span className="lp-font-ui font-semibold tracking-[0.02em] text-[15px] text-[#F3EDE6]">
                ProofyX
              </span>
              <span className="hidden sm:inline-flex items-center gap-1.5 lp-font-mono text-[9.5px] uppercase tracking-[0.16em] px-2.5 py-0.5 rounded-full bg-[#161312] text-[#F3EDE6] border border-[#F3EDE6]/[0.1]">
                <span className="w-1.5 h-1.5 rounded-full bg-[#D4846A]" />
                AI Forensics
              </span>
            </Link>

            <nav className="hidden md:flex items-center gap-7 text-xs font-medium text-[#9B938C]">
              <a href="#telemetry" className="hover:text-[#F3EDE6] transition-colors">Telemetry</a>
              <a href="#platform" className="hover:text-[#F3EDE6] transition-colors">Platform</a>
              <a href="#forensic-analysis" className="hover:text-[#F3EDE6] transition-colors">Forensics</a>
              <Link to="/legal" className="hover:text-[#F3EDE6] transition-colors no-underline">Legal</Link>
              <a href="#enterprise" className="hover:text-[#F3EDE6] transition-colors">Enterprise</a>
            </nav>

            <div className="hidden sm:flex items-center gap-3.5">
              <Link
                to="/dashboard"
                className="text-xs font-medium text-[#9B938C] hover:text-[#F3EDE6] transition-colors no-underline"
              >
                Workspace
              </Link>
              <Link to="/dashboard" className="lp-btn-ghost-copper">
                Open Lab
                <ArrowRight size={13} className="text-[#D4846A]" />
              </Link>
            </div>

            <button
              type="button"
              onClick={() => setMobileMenuOpen((v) => !v)}
              className="md:hidden p-2 rounded-lg text-[#F3EDE6] hover:bg-[#161312]"
              aria-label="Toggle Menu"
            >
              {mobileMenuOpen ? <X size={19} /> : <Menu size={19} />}
            </button>
          </div>

          {mobileMenuOpen && (
            <div className="md:hidden mt-2 rounded-2xl lp-nav-shell px-5 py-4 space-y-3 text-sm">
              <a href="#telemetry" onClick={() => setMobileMenuOpen(false)} className="block text-[#9B938C] hover:text-[#F3EDE6]">Telemetry</a>
              <a href="#platform" onClick={() => setMobileMenuOpen(false)} className="block text-[#9B938C] hover:text-[#F3EDE6]">Platform</a>
              <a href="#forensic-analysis" onClick={() => setMobileMenuOpen(false)} className="block text-[#9B938C] hover:text-[#F3EDE6]">Forensic Analysis</a>
              <Link to="/legal" onClick={() => setMobileMenuOpen(false)} className="block text-[#9B938C] hover:text-[#F3EDE6]">Legal Intelligence</Link>
              <a href="#enterprise" onClick={() => setMobileMenuOpen(false)} className="block text-[#9B938C] hover:text-[#F3EDE6]">Enterprise</a>
              <div className="pt-2 border-t border-[#F3EDE6]/[0.08] flex items-center gap-3">
                <Link to="/dashboard" onClick={() => setMobileMenuOpen(false)} className="lp-btn-ghost-copper w-full justify-center">
                  Open Lab
                </Link>
              </div>
            </div>
          )}
        </div>
      </header>

      {/* ─── Uncluttered Luxury Forensic Hardware Hero ────────── */}
      <section
        ref={heroTrackRef}
        className="relative -mt-[68px] pt-[68px] border-b border-[#F3EDE6]/[0.08] overflow-hidden"
      >
        <div className="relative min-h-[88vh] flex flex-col justify-between">
          {/* Full-bleed continuous looping 3D Forensic Core + Volumetric Prism Beams */}
          <ForensicCoreVideo progressRef={progressRef} background />

          {/* Subtle architectural optical grid overlay */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 lp-oxford-grid opacity-45"
          />

          {/* Foreground 2-Column Hero Grid: 48% Editorial Copy / 52% Open 3D Console */}
          <div className="relative z-10 max-w-7xl mx-auto w-full px-6 flex-1 flex items-center py-10 lg:py-14">
            <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,48fr)_minmax(0,52fr)] gap-10 lg:gap-12 items-center w-full">
              {/* Left Column (~48%): Eyebrow, Headline, Subcopy, Primary + Secondary CTAs */}
              <div className="space-y-6 max-w-xl">
                <motion.div
                  initial={reducedMotion ? false : { opacity: 0, y: 12 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={reducedMotion ? { duration: 0 } : { duration: 0.55, delay: 0.04, ease: FLUID_EASE }}
                  className="inline-flex items-center gap-2.5 lp-font-mono text-[11px] sm:text-xs uppercase tracking-[0.18em] text-[#D4846A]"
                >
                  <span className="w-6 h-px bg-[#D4846A]" />
                  DIGITAL FORENSIC INTELLIGENCE
                </motion.div>

                <motion.h1
                  initial={reducedMotion ? false : { opacity: 0, y: 16 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={reducedMotion ? { duration: 0 } : { duration: 0.65, delay: 0.10, ease: FLUID_EASE }}
                  className="lp-font-ui text-4xl sm:text-5xl lg:text-[64px] xl:text-[74px] font-bold tracking-[-0.03em] leading-[1.02] text-[#F3EDE6]"
                >
                  The Truth Layer for{' '}
                  <span className="text-[#D4846A]">Digital Media.</span>
                </motion.h1>

                <motion.p
                  initial={reducedMotion ? false : { opacity: 0, y: 14 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={reducedMotion ? { duration: 0 } : { duration: 0.65, delay: 0.16, ease: FLUID_EASE }}
                  className="text-sm sm:text-base text-[#9B938C] leading-relaxed max-w-lg"
                >
                  Advanced multimodal AI forensics to investigate synthetic media, deepfakes, and digital authenticity — verifying every pixel, frame, and waveform.
                </motion.p>

                <motion.div
                  initial={reducedMotion ? false : { opacity: 0, y: 12 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={reducedMotion ? { duration: 0 } : { duration: 0.6, delay: 0.22, ease: FLUID_EASE }}
                  className="flex flex-wrap items-center gap-3.5 pt-1"
                >
                  <Link to="/dashboard" className="lp-btn-primary">
                    Start an Investigation
                    <ArrowRight size={15} />
                  </Link>
                  <a href="#optical-telemetry" className="lp-btn-secondary">
                    Explore Telemetry Console
                  </a>
                </motion.div>
              </div>

              {/* Right Column (~52%): Unobstructed showcase for the 3D smoked-glass console */}
              <div className="hidden lg:block pointer-events-none" aria-hidden="true" />
            </div>
          </div>

          {/* Bottom 4-Cell Smoked-Glass HUD Status Strip */}
          <div className="relative z-10 max-w-7xl mx-auto w-full px-6 pb-5 hidden sm:block">
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-2.5 lp-font-mono text-[10.5px] uppercase tracking-[0.14em]">
              <div className="px-3.5 py-2 rounded-lg lp-smoked-glass flex items-center gap-2 text-[#9B938C]">
                <Lock size={12} className="text-[#D4846A] flex-shrink-0" />
                <span>INTEGRITY SECURED · SHA-256</span>
              </div>
              <div className="px-3.5 py-2 rounded-lg lp-smoked-glass flex items-center gap-2 text-[#9B938C]">
                <ShieldCheck size={12} className="text-[#D4846A] flex-shrink-0" />
                <span>AI FORENSICS LIVE</span>
              </div>
              <div className="px-3.5 py-2 rounded-lg lp-smoked-glass flex items-center gap-2 text-[#9B938C]">
                <Layers size={12} className="text-[#D4846A] flex-shrink-0" />
                <span>4-MODALITY PIPELINE</span>
              </div>
              <div className="px-3.5 py-2 rounded-lg lp-smoked-glass flex items-center gap-2 text-[#9B938C]">
                <Database size={12} className="text-[#D4846A] flex-shrink-0" />
                <span>ZERO MEDIA RETENTION</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ─── Below-the-Fold 6-Stage ProofyX Core Pipeline Showcase ─── */}
      <ForensicStageDeck
        scenes={SCENES}
        activeScene={activeScene}
        onSelectScene={setActiveScene}
      />

      {/* ─── Interactive Optical Telemetry Cockpit Showcase ─────────── */}
      <OpticalTelemetryShowcase />

      {/* ─── Platform Architecture (3 Focused Environments) ─────────── */}
      <section id="platform" className="bg-[#0B0A0A] py-20 border-b border-[#F3EDE6]/[0.08]">
        <motion.div
          initial={reducedMotion || !supportsInView ? false : { opacity: 0, y: 20 }}
          animate={!supportsInView ? { opacity: 1, y: 0 } : undefined}
          whileInView={supportsInView ? { opacity: 1, y: 0 } : undefined}
          viewport={{ once: true, amount: 0.16 }}
          transition={reducedMotion || !supportsInView ? { duration: 0 } : { duration: 0.65, ease: FLUID_EASE }}
          className="lp-container space-y-12"
        >
          <div className="max-w-2xl space-y-3">
            <p className="lp-font-mono text-[11px] uppercase tracking-[0.18em] text-[#D4846A]">
              Platform Architecture
            </p>
            <h2 className="lp-font-ui text-3xl sm:text-4xl font-semibold tracking-tight text-[#F3EDE6]">
              Built for investigators, legal teams, and institutional reviewers.
            </h2>
            <p className="text-sm text-[#9B938C] leading-relaxed">
              Every operational screen prioritizes evidence legibility, honest statistical boundaries, and clear separation between technical findings and legal research.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
            {PLATFORM_PILLARS.map(({ icon: Icon, code, title, desc, link, cta }) => (
              <div
                key={title}
                className="lp-smoked-glass hover:-translate-y-0.5 hover:border-[#D4846A]/55 rounded-2xl p-6 flex flex-col justify-between gap-6"
              >
                <div className="space-y-3.5">
                  <div className="flex items-center justify-between">
                    <span className="lp-font-mono text-[10.5px] tracking-wider text-[#D4846A]">
                      {code}
                    </span>
                    <div className="w-9 h-9 rounded-lg bg-[#0B0A0A] border border-[#D4846A]/35 text-[#D4846A] flex items-center justify-center">
                      <Icon size={17} />
                    </div>
                  </div>
                  <h3 className="text-lg font-semibold text-[#F3EDE6]">{title}</h3>
                  <p className="text-sm text-[#9B938C] leading-relaxed">{desc}</p>
                </div>
                <Link
                  to={link}
                  className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#D4846A] hover:text-[#F3EDE6] transition-colors no-underline"
                >
                  {cta}
                  <ArrowRight size={14} />
                </Link>
              </div>
            ))}
          </div>
        </motion.div>
      </section>

      {/* ─── Multimodal Forensic Capabilities ───────────────────────── */}
      <section id="forensic-analysis" className="bg-[#0B0A0A] py-20 border-b border-[#F3EDE6]/[0.08]">
        <motion.div
          initial={reducedMotion || !supportsInView ? false : { opacity: 0, y: 20 }}
          animate={!supportsInView ? { opacity: 1, y: 0 } : undefined}
          whileInView={supportsInView ? { opacity: 1, y: 0 } : undefined}
          viewport={{ once: true, amount: 0.16 }}
          transition={reducedMotion || !supportsInView ? { duration: 0 } : { duration: 0.65, ease: FLUID_EASE }}
          className="lp-container space-y-12"
        >
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
            <div className="max-w-2xl space-y-3">
              <p className="lp-font-mono text-[11px] uppercase tracking-[0.18em] text-[#D4846A]">
                Forensic Analysis Suite
              </p>
              <h2 className="lp-font-ui text-3xl sm:text-4xl font-semibold tracking-tight text-[#F3EDE6]">
                Multimodal inspection with transparent model boundaries.
              </h2>
            </div>
            <Link
              to="/dashboard"
              className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#D4846A] hover:underline"
            >
              Open Workspace
              <ArrowRight size={14} />
            </Link>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {MODALITIES.map(({ icon: Icon, title, engines, desc, to }) => (
              <Link
                key={title}
                to={to}
                className="group p-5 rounded-2xl lp-smoked-glass hover:-translate-y-0.5 hover:border-[#D4846A]/55 no-underline flex flex-col justify-between gap-4"
              >
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <div className="w-8 h-8 rounded-lg bg-[#0B0A0A] border border-[#F3EDE6]/[0.1] text-[#D4846A] flex items-center justify-center">
                      <Icon size={16} />
                    </div>
                    <span className="lp-font-mono text-[10px] text-[#9B938C]">{engines}</span>
                  </div>
                  <h3 className="text-sm font-semibold text-[#F3EDE6] group-hover:text-[#D4846A] transition-colors">
                    {title}
                  </h3>
                  <p className="text-xs text-[#9B938C] leading-relaxed">{desc}</p>
                </div>
                <span className="text-xs font-medium text-[#D4846A] inline-flex items-center gap-1">
                  Open module <ArrowRight size={12} />
                </span>
              </Link>
            ))}
          </div>
        </motion.div>
      </section>

      {/* ─── Enterprise Accountability & Methodology ────────────────── */}
      <section id="enterprise" className="bg-[#0B0A0A] py-20 border-b border-[#F3EDE6]/[0.08]">
        <motion.div
          initial={reducedMotion || !supportsInView ? false : { opacity: 0, y: 20 }}
          animate={!supportsInView ? { opacity: 1, y: 0 } : undefined}
          whileInView={supportsInView ? { opacity: 1, y: 0 } : undefined}
          viewport={{ once: true, amount: 0.14 }}
          transition={reducedMotion || !supportsInView ? { duration: 0 } : { duration: 0.65, ease: FLUID_EASE }}
          className="lp-container max-w-5xl space-y-12"
        >
          <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
            <div className="p-5 rounded-2xl lp-smoked-glass space-y-1.5">
              <p className="lp-font-mono text-[10.5px] uppercase tracking-wider text-[#D4846A]">
                Measured Evaluation
              </p>
              <p className="lp-font-mono text-2xl font-semibold text-[#F3EDE6]">82.5%</p>
              <p className="text-xs text-[#9B938C] leading-relaxed">
                CorefakeNet accuracy measured on 332 held-out portraits. Independent audio evaluation is in progress.
              </p>
            </div>
            <div className="p-5 rounded-2xl lp-smoked-glass space-y-1.5">
              <p className="lp-font-mono text-[10.5px] uppercase tracking-wider text-[#D4846A]">
                Evidence Integrity
              </p>
              <p className="lp-font-mono text-2xl font-semibold text-[#F3EDE6]">SHA-256 · C2PA</p>
              <p className="text-xs text-[#9B938C] leading-relaxed">
                Cryptographic digests, timestamps, and per-model breakdowns structured to support BSA 2023 §63 workflows.
              </p>
            </div>
            <div className="p-5 rounded-2xl lp-smoked-glass space-y-1.5">
              <p className="lp-font-mono text-[10.5px] uppercase tracking-wider text-[#D4846A]">
                Privacy Architecture
              </p>
              <p className="lp-font-mono text-2xl font-semibold text-[#F3EDE6]">Zero Retention</p>
              <p className="text-xs text-[#9B938C] leading-relaxed">
                Uploaded media is processed in temporary memory and discarded immediately; files are never used for training.
              </p>
            </div>
          </div>

          <div className="space-y-5">
            <div className="space-y-2">
              <p className="lp-font-mono text-[11px] uppercase tracking-[0.18em] text-[#D4846A]">
                Methodology &amp; Governance
              </p>
              <h2 className="lp-font-ui text-3xl font-semibold tracking-tight text-[#F3EDE6]">
                Frequently Asked Questions
              </h2>
            </div>

            <div className="divide-y divide-[#F3EDE6]/[0.08] rounded-2xl lp-smoked-glass overflow-hidden">
              {FAQS.map((item, idx) => {
                const open = activeFaq === idx;
                return (
                  <div key={item.q}>
                    <button
                      type="button"
                      onClick={() => setActiveFaq(open ? null : idx)}
                      className="w-full px-5 py-4 text-left flex items-center justify-between gap-4 hover:bg-[#F3EDE6]/[0.03] transition-colors"
                    >
                      <span className="text-sm font-medium text-[#F3EDE6]">{item.q}</span>
                      <ChevronDown
                        size={16}
                        className={`text-[#D4846A] flex-shrink-0 transition-transform ${open ? 'rotate-180' : ''}`}
                      />
                    </button>
                    {open && (
                      <div className="px-5 pb-4 text-sm text-[#9B938C] leading-relaxed">
                        {item.a}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>

          <div className="p-6 sm:p-8 rounded-2xl lp-smoked-glass border-[#D4846A]/35 flex flex-col sm:flex-row sm:items-center justify-between gap-5">
            <div className="space-y-1.5">
              <p className="lp-font-ui text-2xl font-semibold text-[#F3EDE6]">
                Begin a forensic investigation.
              </p>
              <p className="text-xs text-[#9B938C]">
                Inspect media across all modalities, triage flagged cases, and research source-grounded legal references.
              </p>
            </div>
            <div className="flex flex-wrap gap-2.5 flex-shrink-0">
              <Link to="/dashboard" className="lp-btn-primary">
                Start an Investigation
                <ArrowRight size={14} />
              </Link>
              <a
                href="https://sherloc.unodc.org/cld/v3/sherloc/cldb/index.html"
                target="_blank"
                rel="noopener noreferrer"
                className="lp-btn-secondary"
              >
                UNODC SHERLOC
                <ExternalLink size={13} />
              </a>
            </div>
          </div>
        </motion.div>
      </section>

      {/* ─── Footer ─────────────────────────────────────────────────── */}
      <footer className="bg-[#0B0A0A] text-[#9B938C] py-10 text-xs">
        <div className="lp-container flex flex-col sm:flex-row items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <ProofyxMonogram size={22} />
            <span className="lp-font-mono font-semibold tracking-[0.14em] uppercase text-[#F3EDE6]">PROOFYX</span>
            <span>·</span>
            <span>Digital Media Forensics &amp; Evidence Intelligence</span>
          </div>
          <div className="flex items-center gap-5 lp-font-mono text-[11px]">
            <span className="inline-flex items-center gap-1"><Lock size={11} className="text-[#D4846A]" /> Zero Media Retention</span>
            <span className="inline-flex items-center gap-1"><Database size={11} className="text-[#D4846A]" /> SHA-256 Logged</span>
            <span className="inline-flex items-center gap-1"><CheckCircle2 size={11} className="text-[#D4846A]" /> Explainable Evidence</span>
          </div>
        </div>
      </footer>
    </div>
  );
}
