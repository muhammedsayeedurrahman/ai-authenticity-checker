import React, { useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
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
import CinematicInstrumentVideo from '../components/CinematicInstrumentVideo';
import ForensicStageDeck from '../components/ForensicStageDeck';
import OpticalTelemetryShowcase from '../components/OpticalTelemetryShowcase';
import { PROOFYX_MEDIA, clipProps } from '../data/mediaLibrary';
import useCinematicScroll from '../hooks/useCinematicScroll';
import '../landing.css';

const PLATFORM_PILLARS = [
  {
    icon: ShieldCheck,
    title: 'Investigation Workspace',
    desc: 'An analytical dashboard built around a Priority Review Queue, sample-transparent telemetry, and per-model image, video, audio, and document pipelines.',
    link: '/dashboard',
    cta: 'Open Investigation Overview',
  },
  {
    icon: Scale,
    title: 'Source-Grounded Legal Research',
    desc: 'Separates binding Indian statutory provisions (BNS 2023, IT Act 2000, BSA 2023 §63, IT Rules 2026) from comparative international UNODC SHERLOC databases.',
    link: '/legal',
    cta: 'Open Legal Intelligence',
  },
  {
    icon: FileCheck2,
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
  const rootRef = useRef(null);
  useCinematicScroll(rootRef);

  const reducedMotion =
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const supportsInView = typeof IntersectionObserver !== 'undefined';

  return (
    <div ref={rootRef} className="min-h-screen bg-[#0B0A0A] text-[#F3EDE6] font-sans antialiased selection:bg-[#D4846A]/30 selection:text-[#F3EDE6]">
      {/* ─── Floating Smoked-Glass Navigation Bar ─────────── */}
      <header className="sticky top-0 z-50 pt-3 px-4 sm:px-6 pointer-events-none">
        <div className="lp-container !px-0 pointer-events-auto">
          <div className="lp-nav-shell h-14 px-4 sm:px-5 flex items-center justify-between gap-4">
            <Link to="/" className="flex items-center gap-2.5 no-underline">
              <ProofyxMonogram size={26} />
              <span className="font-semibold tracking-[-0.01em] text-base text-[#F3EDE6]">
                ProofyX
              </span>
            </Link>

            <nav className="hidden md:flex items-center gap-7 text-sm font-medium text-[#9B938C]">
              <a href="#telemetry" className="hover:text-[#F3EDE6] transition-colors">Exploded Core</a>
              <a href="#optical-decomposition" className="hover:text-[#F3EDE6] transition-colors">Optical Inspection</a>
              <a href="#platform" className="hover:text-[#F3EDE6] transition-colors">Platform</a>
              <a href="#forensic-analysis" className="hover:text-[#F3EDE6] transition-colors">Forensics</a>
              <Link to="/legal" className="hover:text-[#F3EDE6] transition-colors no-underline">Legal</Link>
              <a href="#enterprise" className="hover:text-[#F3EDE6] transition-colors">Enterprise</a>
            </nav>

            <div className="hidden sm:flex items-center gap-3.5">
              <Link
                to="/dashboard"
                className="text-sm font-medium text-[#9B938C] hover:text-[#F3EDE6] transition-colors no-underline"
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
              className="md:hidden p-3 rounded-lg text-[#F3EDE6] hover:bg-[#161312]"
              aria-label="Toggle Menu"
            >
              {mobileMenuOpen ? <X size={19} /> : <Menu size={19} />}
            </button>
          </div>

          {mobileMenuOpen && (
            <div className="md:hidden mt-2 rounded-2xl lp-nav-shell px-5 py-4 space-y-3 text-sm">
              <a href="#telemetry" onClick={() => setMobileMenuOpen(false)} className="block text-[#9B938C] hover:text-[#F3EDE6]">Exploded Core</a>
              <a href="#optical-decomposition" onClick={() => setMobileMenuOpen(false)} className="block text-[#9B938C] hover:text-[#F3EDE6]">Optical Inspection</a>
              <a href="#platform" onClick={() => setMobileMenuOpen(false)} className="block text-[#9B938C] hover:text-[#F3EDE6]">Platform</a>
              <a href="#forensic-analysis" onClick={() => setMobileMenuOpen(false)} className="block text-[#9B938C] hover:text-[#F3EDE6]">Forensic Analysis</a>
              <Link to="/legal" onClick={() => setMobileMenuOpen(false)} className="block text-[#9B938C] hover:text-[#F3EDE6]">Legal Intelligence</Link>
              <a href="#enterprise" onClick={() => setMobileMenuOpen(false)} className="block text-[#9B938C] hover:text-[#F3EDE6]">Enterprise</a>
              <div className="pt-2 border-t border-[#F3EDE6]/[0.10] flex items-center gap-3">
                <Link to="/dashboard" onClick={() => setMobileMenuOpen(false)} className="lp-btn-ghost-copper w-full justify-center">
                  Open Lab
                </Link>
              </div>
            </div>
          )}
        </div>
      </header>

      {/* ─── Hero: Editorial Copy (42%) + Video 05 Cylindrical Optical Instrument (58%) ─── */}
      <section className="relative -mt-[68px] pt-[68px] border-b border-[#F3EDE6]/[0.10] overflow-hidden bg-[#0B0A0A]">
        <div className="relative min-h-[88vh] flex flex-col justify-between">
          {/* Preserved existing atmospheric obsidian + copper key lighting + reticle grid */}
          <div aria-hidden="true" className="pointer-events-none absolute inset-0 overflow-hidden bg-[#0B0A0A]">
            <img
              src="/forensic-core-poster.jpg?v=2"
              alt=""
              className="w-full h-full object-cover opacity-15 scale-[1.02]"
              style={{ filter: 'saturate(0.55) sepia(0.12) contrast(1.12) brightness(0.65)' }}
            />
            <div
              className="absolute inset-0"
              style={{
                background:
                  'radial-gradient(circle 540px at 74% 48%, rgba(212,132,106,0.12) 0%, rgba(182,108,67,0.04) 44%, transparent 74%), linear-gradient(180deg, rgba(11,10,10,0.78) 0%, rgba(11,10,10,0.34) 46%, rgba(11,10,10,0.96) 100%)',
              }}
            />
          </div>

          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 lp-oxford-grid opacity-35"
          />

          {/* Foreground 2-Column Hero: Clear space for headline/CTA on left, Video 05 on right */}
          <div className="relative z-10 max-w-7xl mx-auto w-full px-6 flex-1 flex items-center py-10 lg:py-14">
            <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,42fr)_minmax(0,58fr)] gap-8 lg:gap-10 items-center w-full">
              {/* Left Column (~42%): Editorial Headline, Concise Description & CTAs */}
              <div data-cine="hero-copy" className="space-y-6 max-w-xl">
                <p className="t-kicker">Digital forensic intelligence</p>

                <motion.h1
                  initial={reducedMotion ? false : { opacity: 0, y: 16 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={reducedMotion ? { duration: 0 } : { duration: 0.65, delay: 0.08, ease: FLUID_EASE }}
                  className="t-display text-[#F3EDE6]"
                >
                  The truth layer for <em>digital media.</em>
                </motion.h1>

                <motion.p
                  initial={reducedMotion ? false : { opacity: 0, y: 14 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={reducedMotion ? { duration: 0 } : { duration: 0.65, delay: 0.14, ease: FLUID_EASE }}
                  className="text-base text-[#9B938C] leading-[1.6] max-w-md"
                >
                  Precision multimodal AI forensics to examine synthetic imagery, deepfake video, cloned speech, and manipulated documents — separating evidence layer by layer.
                </motion.p>

                <motion.div
                  initial={reducedMotion ? false : { opacity: 0, y: 12 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={reducedMotion ? { duration: 0 } : { duration: 0.6, delay: 0.2, ease: FLUID_EASE }}
                  className="flex flex-wrap items-center gap-3.5 pt-1"
                >
                  <Link to="/dashboard" className="lp-btn-primary">
                    Start an Investigation
                    <ArrowRight size={15} />
                  </Link>
                  <a href="#telemetry" className="lp-btn-secondary">
                    Inspect Exploded Core
                  </a>
                </motion.div>
              </div>

              {/* Right Column (~58%): Original Video 05 — Cylindrical Optical Instrument (unmodified) */}
              <div data-cine="hero-media" className="w-full relative">
                <CinematicInstrumentVideo
                  {...clipProps(PROOFYX_MEDIA.hero)}
                  eager
                  className="!rounded-none !shadow-none !bg-transparent lg:scale-[1.12]"
                />
              </div>
            </div>
          </div>

          {/* Integrity facts as one quiet line instead of four boxed cells */}
          <ul className="relative z-10 max-w-7xl mx-auto w-full px-6 pb-6 hidden sm:flex flex-wrap gap-x-8 gap-y-1.5 text-sm text-[#9B938C]">
            <li className="inline-flex items-center gap-2"><Lock size={13} className="text-[#D4846A]" />SHA-256 integrity</li>
            <li className="inline-flex items-center gap-2"><Layers size={13} className="text-[#D4846A]" />Image, video, audio and document pipelines</li>
            <li className="inline-flex items-center gap-2"><Database size={13} className="text-[#D4846A]" />In-memory media processing</li>
          </ul>
        </div>
      </section>

      {/* ─── Independent Scroll-Driven WebGL Exploded Optical Instrument ─── */}
      <ForensicStageDeck
        activeScene={activeScene}
        onSelectScene={setActiveScene}
      />

      {/* ─── Curtain-Reveal Following Sections (explicit z-20 stacking context) ─── */}
      <div className="relative z-20 bg-[#0B0A0A] shadow-[0_-24px_64px_rgba(0,0,0,0.82)]">
        {/* ─── Video 03: Exploded-View Workflow Supporting Visual (unmodified original) ─── */}
        <section id="exploded-reference" className="bg-[#0B0A0A] py-20 border-b border-[#F3EDE6]/[0.10]">
          <div className="lp-container">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 lg:gap-12 items-center">
              <div data-cine="text" className="lg:col-span-5 space-y-5">
                <p className="t-kicker">Exploded view</p>
                <h2 className="t-h2 text-[#F3EDE6]">
                  Precision optical assembly in <em>continuous cutaway.</em>
                </h2>
                <p className="text-sm text-[#9B938C] leading-relaxed">
                  Original exploded-assembly product footage illustrating how front glass elements, retaining collars, the rose-copper optical core, and rear chassis align along one shared forensic axis alongside the interactive WebGL model above.
                </p>
              </div>

              <div className="lg:col-span-7">
                <div data-cine="frame">
                  <CinematicInstrumentVideo
                    {...clipProps(PROOFYX_MEDIA.explodedSupporting)}
                  />
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* ─── Video 01: Optical Ring Separation / Forensic Decomposition (unmodified original) ─── */}
        <section id="optical-decomposition" className="bg-[#161312]/45 py-20 border-b border-[#F3EDE6]/[0.10]">
          <div className="lp-container">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 lg:gap-12 items-center">
              <div className="lg:col-span-7 order-2 lg:order-1">
                <div data-cine="frame">
                  <CinematicInstrumentVideo
                    {...clipProps(PROOFYX_MEDIA.opticalDecomposition)}
                  />
                </div>
              </div>

              <div data-cine="text" className="lg:col-span-5 order-1 lg:order-2 space-y-5">
                <p className="t-kicker">Decomposition</p>
                <h2 className="t-h2 text-[#F3EDE6]">
                  Isolate every stratum before <em>scoring synthesis.</em>
                </h2>
                <p className="text-sm text-[#9B938C] leading-relaxed">
                  Uploaded media is decomposed into independent spatial, spectral, temporal, and compression layers — evaluated separately by each detector, then reassembled with cryptographic SHA-256 chain-of-custody hashes.
                </p>
                <dl className="grid grid-cols-2 gap-6 pt-5 border-t border-[#F3EDE6]/[0.10] text-sm">
                  <div>
                    <dt className="text-[#9B938C]">Chain of custody</dt>
                    <dd className="mt-1 font-medium text-[#F3EDE6]">SHA-256 &amp; timestamps</dd>
                  </div>
                  <div>
                    <dt className="text-[#9B938C]">Explainability</dt>
                    <dd className="mt-1 font-medium text-[#F3EDE6]">Grad-CAM · FFT · ELA</dd>
                  </div>
                </dl>
              </div>
            </div>
          </div>
        </section>

        {/* ─── Videos 02 & 06: Macro Aperture & Side-Profile Optical Cross-Section (unmodified originals) ─── */}
        <section id="internal-inspection" className="bg-[#0B0A0A] py-20 border-b border-[#F3EDE6]/[0.10]">
          <div className="lp-container space-y-12">
            <div data-cine="text" className="max-w-2xl space-y-3">
              <p className="t-kicker">Internal inspection</p>
              <h2 className="t-h2 text-[#F3EDE6]">
                Aperture-level scrutiny and <em>cross-section clarity.</em>
              </h2>
              <p className="text-sm text-[#9B938C] leading-relaxed">
                From macro aperture focus on localized pixel manipulation to side-profile optical cross-sections exposing stacked analytical layers, every detector output remains inspectable by human reviewers.
              </p>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {/* Video 02 — Macro Aperture Inspection */}
              <div className="space-y-4">
                <div data-cine="frame">
                  <CinematicInstrumentVideo
                    {...clipProps(PROOFYX_MEDIA.macroAperture)}
                  />
                </div>
                <div className="space-y-1.5 pt-1">
                  <h3 className="text-lg font-semibold tracking-[-0.01em] text-[#F3EDE6]">
                    Macro Aperture Inspection
                  </h3>
                  <p className="text-sm text-[#9B938C] leading-[1.6]">
                    Zooms into localized facial blending seams, diffusion noise residuals, and Grad-CAM attention hot zones without obscuring original image evidence.
                  </p>
                </div>
              </div>

              {/* Video 06 — Side-Profile Optical Cross-Section */}
              <div className="space-y-4">
                <div data-cine="frame">
                  <CinematicInstrumentVideo
                    {...clipProps(PROOFYX_MEDIA.internalProfile)}
                  />
                </div>
                <div className="space-y-1.5 pt-1">
                  <h3 className="text-lg font-semibold tracking-[-0.01em] text-[#F3EDE6]">
                    Internal Optical Cross-Section
                  </h3>
                  <p className="text-sm text-[#9B938C] leading-[1.6]">
                    Reveals sequential lens elements mirroring multi-stage verification across ViT, CLIP, 2D FFT spectral transforms, Wav2Vec2 voice models, and document ELA.
                  </p>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* ─── Interactive Optical Telemetry Cockpit Showcase ─────────── */}
        <OpticalTelemetryShowcase />

        {/* ─── Platform Architecture (3 Focused Environments) ─────────── */}
        <section id="platform" className="bg-[#0B0A0A] py-20 border-b border-[#F3EDE6]/[0.10]">
          <motion.div
            initial={reducedMotion || !supportsInView ? false : { opacity: 0, y: 20 }}
            animate={!supportsInView ? { opacity: 1, y: 0 } : undefined}
            whileInView={supportsInView ? { opacity: 1, y: 0 } : undefined}
            viewport={{ once: true, amount: 0.16 }}
            transition={reducedMotion || !supportsInView ? { duration: 0 } : { duration: 0.65, ease: FLUID_EASE }}
            className="lp-container space-y-12"
          >
            <div className="max-w-2xl space-y-3">
              <h2 className="t-h2 text-[#F3EDE6]">
                Built for investigators, legal teams, and institutional reviewers.
              </h2>
              <p className="text-sm text-[#9B938C] leading-relaxed">
                Every operational screen prioritizes evidence legibility, honest statistical boundaries, and clear separation between technical findings and legal research.
              </p>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
              {PLATFORM_PILLARS.map(({ icon: Icon, title, desc, link, cta }) => (
                <div
                  key={title}
                  className="lp-smoked-glass hover:-translate-y-0.5 hover:border-[#D4846A]/55 rounded-2xl p-6 flex flex-col justify-between gap-6"
                >
                  <div className="space-y-3.5">
                    <div className="flex items-center gap-3">
                      <div className="w-9 h-9 flex-shrink-0 rounded-lg bg-[#0B0A0A] border border-[#D4846A]/35 text-[#D4846A] flex items-center justify-center">
                        <Icon size={17} />
                      </div>
                      <h3 className="text-lg font-semibold text-[#F3EDE6]">{title}</h3>
                    </div>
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
        <section id="forensic-analysis" className="bg-[#0B0A0A] py-20 border-b border-[#F3EDE6]/[0.10]">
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
                <h2 className="t-h2 text-[#F3EDE6]">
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
                      <div className="w-8 h-8 rounded-lg bg-[#0B0A0A] border border-[#F3EDE6]/[0.10] text-[#D4846A] flex items-center justify-center">
                        <Icon size={16} />
                      </div>
                      <span className="t-meta text-[#9B938C]">{engines}</span>
                    </div>
                    <h3 className="text-sm font-semibold text-[#F3EDE6] group-hover:text-[#D4846A] transition-colors">
                      {title}
                    </h3>
                    <p className="text-sm text-[#9B938C] leading-[1.6]">{desc}</p>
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
        <section id="enterprise" className="bg-[#0B0A0A] py-20 border-b border-[#F3EDE6]/[0.10]">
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
                <p className="text-sm font-medium text-[#9B938C]">
                  Measured Evaluation
                </p>
                <p className="font-mono text-2xl font-medium tabular-nums text-[#F3EDE6]">82.5%</p>
                <p className="text-sm text-[#9B938C] leading-[1.6]">
                  CorefakeNet accuracy measured on 332 held-out portraits. Independent audio evaluation is in progress.
                </p>
              </div>
              <div className="p-5 rounded-2xl lp-smoked-glass space-y-1.5">
                <p className="text-sm font-medium text-[#9B938C]">
                  Evidence Integrity
                </p>
                <p className="font-mono text-2xl font-medium tabular-nums text-[#F3EDE6]">SHA-256 · C2PA</p>
                <p className="text-sm text-[#9B938C] leading-[1.6]">
                  Cryptographic digests, timestamps, and per-model breakdowns structured to support BSA 2023 §63 workflows.
                </p>
              </div>
              <div className="p-5 rounded-2xl lp-smoked-glass space-y-1.5">
                <p className="text-sm font-medium text-[#9B938C]">
                  Media Handling
                </p>
                <p className="font-mono text-2xl font-medium tabular-nums text-[#F3EDE6]">In-Memory</p>
                <p className="text-sm text-[#9B938C] leading-[1.6]">
                  Uploaded media is processed in temporary memory and removed after analysis; only metadata (scores, timestamps, filename, SHA-256 hash) is logged to workspace history.
                </p>
              </div>
            </div>

            <div className="space-y-5">
              <div className="space-y-2">
                <h2 className="t-h2 text-[#F3EDE6]">
                  Frequently Asked Questions
                </h2>
              </div>

              <div className="divide-y divide-[#F3EDE6]/[0.10] rounded-2xl lp-smoked-glass overflow-hidden">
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
                <p className="text-2xl font-semibold tracking-[-0.02em] text-[#F3EDE6]">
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
        <footer className="bg-[#0B0A0A] text-[#9B938C] py-10 text-sm">
          <div className="lp-container flex flex-col sm:flex-row items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <ProofyxMonogram size={22} />
              <span className="font-semibold text-[#F3EDE6]">ProofyX</span>
              <span>·</span>
              <span>Digital Media Forensics &amp; Evidence Intelligence</span>
            </div>
            <div className="flex items-center gap-5 text-xs">
              <span className="inline-flex items-center gap-1"><Lock size={11} className="text-[#D4846A]" /> In-Memory Processing</span>
              <span className="inline-flex items-center gap-1"><Database size={11} className="text-[#D4846A]" /> SHA-256 Logged</span>
              <span className="inline-flex items-center gap-1"><CheckCircle2 size={11} className="text-[#D4846A]" /> Explainable Evidence</span>
            </div>
          </div>
        </footer>
      </div>
    </div>
  );
}
