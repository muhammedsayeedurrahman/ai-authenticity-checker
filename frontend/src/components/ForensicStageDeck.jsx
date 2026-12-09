import React, { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import { PROOFYX_MEDIA } from '../data/mediaLibrary';

const ExplodedOpticalCore3D = lazy(() => import('./ExplodedOpticalCore3D'));

const EXPLODED_SCENES = [
  {
    num: '01',
    code: '01 / ASSEMBLED INSTRUMENT',
    mechanicalState: 'LOCKED HOUSING',
    range: '0–12%',
    progress: 0.05,
    title: 'Fully assembled optical instrument.',
    desc: 'The machined obsidian and titanium enclosure begins sealed. Media is ingested in isolated memory while SHA-256 hashes and container headers lock chain of custody.',
    specs: [
      { label: 'Assembly', value: 'Fully Sealed' },
      { label: 'Digest', value: 'SHA-256 Lock' },
      { label: 'Metadata', value: 'EXIF / Container' },
      { label: 'Retention', value: 'In-Memory Only' },
    ],
  },
  {
    num: '02',
    code: '02 / FRONT COVER RELEASE',
    mechanicalState: 'COVER SEPARATION',
    range: '12–24%',
    progress: 0.18,
    title: 'Front optical cover separates.',
    desc: 'The front bezel glides forward along the optical Z-axis, unsealing the aperture as image frames, video keyframes, and acoustic streams prepare for isolation.',
    specs: [
      { label: 'Component', value: 'Front Optical Cover' },
      { label: 'Motion', value: 'Axial Release' },
      { label: 'Modalities', value: 'Image · Video · Audio' },
      { label: 'Alignment', value: 'Optical Z-Axis' },
    ],
  },
  {
    num: '03',
    code: '03 / RETAINING RING ADVANCE',
    mechanicalState: 'RING CALIBRATION',
    range: '24–37%',
    progress: 0.30,
    title: 'Outer retaining ring moves forward.',
    desc: 'The brushed-titanium retaining collar advances and indexes its engraved radial scale, registering native spatial resolution before detector preprocessing.',
    specs: [
      { label: 'Component', value: 'Titanium Ring' },
      { label: 'Indexing', value: 'Radial Calibration' },
      { label: 'Resolution', value: 'Native Pixels' },
      { label: 'Integrity', value: 'Lossless Path' },
    ],
  },
  {
    num: '04',
    code: '04 / OPTICAL LAYER SEPARATION',
    mechanicalState: 'GLASS DOUBLET SPLIT',
    range: '37–50%',
    progress: 0.44,
    title: 'Transparent optical layers separate.',
    desc: 'Primary convex glass and secondary lens doublets decouple along the optical axis—mirroring separation into RGB pixel strata, 2D FFT spectra, and ELA compression planes.',
    specs: [
      { label: 'Components', value: 'Dual Glass Layers' },
      { label: 'Spatial', value: 'RGB + 2D FFT' },
      { label: 'Document', value: 'Classical ELA' },
      { label: 'Temporal', value: 'Keyframe Stream' },
    ],
  },
  {
    num: '05',
    code: '05 / COPPER CORE REVEAL',
    mechanicalState: 'COPPER ELEMENT ACTIVE',
    range: '50–63%',
    progress: 0.56,
    title: 'Copper optical element is revealed.',
    desc: 'The translucent rose-copper internal element illuminates as Vision Transformer, CLIP, Wav2Vec2, and spectral engines inspect potential synthetic artifacts.',
    specs: [
      { label: 'Component', value: 'Rose-Copper Core' },
      { label: 'Vision', value: 'ViT · CLIP · FFT' },
      { label: 'Acoustic', value: 'Wav2Vec2 Voice' },
      { label: 'Explainability', value: 'Grad-CAM Map' },
    ],
  },
  {
    num: '06',
    code: '06 / INTERNAL MECHANICS',
    mechanicalState: 'SENSOR & BARREL',
    range: '63–76%',
    progress: 0.70,
    title: 'Internal mechanical assembly becomes visible.',
    desc: 'The central silicon sensor assembly and helicoid inner barrel open behind the copper core, exposing cross-modal correlation and localized confidence calibration.',
    specs: [
      { label: 'Components', value: 'Sensor + Inner Barrel' },
      { label: 'Fusion', value: 'Cross-Modal' },
      { label: 'Triage', value: 'Priority Queue' },
      { label: 'Bounds', value: 'Confidence Bands' },
    ],
  },
  {
    num: '07',
    code: '07 / COMPLETE EXPLODED VIEW',
    mechanicalState: 'FULL 8-PART CUTAWAY',
    range: '76–88%',
    progress: 0.82,
    title: 'Complete exploded view.',
    desc: 'All eight optical and mechanical assemblies suspend cleanly along the shared axis—mapping every model score, visual heatmap, and statutory legal reference side by side.',
    specs: [
      { label: 'Depth', value: '8-Assembly Cutaway' },
      { label: 'Legal Ref', value: 'BNS · IT Act · BSA' },
      { label: 'Global Ref', value: 'UNODC SHERLOC' },
      { label: 'Review', value: 'Human-Verified' },
    ],
  },
  {
    num: '08',
    code: '08 / LOCKED REASSEMBLY',
    mechanicalState: 'SEALED EVIDENCE',
    range: '88–100%',
    progress: 0.96,
    title: 'All components return to assembled positions.',
    desc: 'Every optical ring, glass layer, copper core, and chassis element glides smoothly back into lock—sealing per-model findings, hashes, and complaint worksheets for audit.',
    specs: [
      { label: 'State', value: 'Locked & Reassembled' },
      { label: 'Traceability', value: 'Audit History' },
      { label: 'Evidence Ref', value: 'BSA 2023 §63' },
      { label: 'Export', value: 'Worksheet / JSON' },
    ],
  },
];

// Scroll progress at which each stage after the first begins (matches getSceneIndexForProgress)
const STAGE_BOUNDS = [0.12, 0.24, 0.37, 0.5, 0.63, 0.76, 0.88];

function getSceneIndexForProgress(p) {
  if (p < 0.12) return 0;
  if (p < 0.24) return 1;
  if (p < 0.37) return 2;
  if (p < 0.50) return 3;
  if (p < 0.63) return 4;
  if (p < 0.76) return 5;
  if (p < 0.88) return 6;
  return 7;
}

const FLUID_EASE = [0.22, 1, 0.36, 1];

/**
 * Scroll-Driven 8-Stage Exploded Optical Instrument Experience.
 * Uses a native sticky pinned desktop track (460vh) coupled to GSAP ScrollTrigger
 * (zero scroll hijacking, deterministic forward & reverse scrubbing) and a clean
 * non-pinned interactive stage selector on tablet/mobile (<1024px).
 */
export default function ForensicStageDeck({ activeScene: controlledScene, onSelectScene }) {
  const [localScene, setLocalScene] = useState(0);
  const activeScene = typeof controlledScene === 'number' ? controlledScene : localScene;

  const trackRef = useRef(null);
  const scrollProgressRef = useRef(0.0);
  const progressBarRef = useRef(null);
  const progressPctRef = useRef(null);
  const activeIdxRef = useRef(0);

  const reducedMotion =
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const setSceneIndex = useCallback(
    (idx) => {
      activeIdxRef.current = idx;
      if (typeof onSelectScene === 'function') {
        onSelectScene(idx);
      } else {
        setLocalScene(idx);
      }
    },
    [onSelectScene],
  );

  // Desktop scroll-linked exploded progression via GSAP ScrollTrigger (reversible)
  useEffect(() => {
    const track = trackRef.current;
    if (!track || typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return undefined;
    }

    if (reducedMotion) return undefined;

    const desktopQuery = window.matchMedia('(min-width: 1024px)');
    if (!desktopQuery.matches) return undefined;

    gsap.registerPlugin(ScrollTrigger);

    const ctx = gsap.context(() => {
      ScrollTrigger.create({
        trigger: track,
        start: 'top top',
        end: 'bottom bottom',
        scrub: true,
        onUpdate: (self) => {
          const p = self.progress;
          scrollProgressRef.current = p;
          track.style.setProperty('--deck-p', p.toFixed(3));

          const pct = Math.round(p * 100);
          if (progressBarRef.current) {
            progressBarRef.current.style.transform = `scaleX(${Math.max(0.03, p)})`;
          }
          if (progressPctRef.current) {
            progressPctRef.current.textContent = `${String(pct).padStart(2, '0')}%`;
          }

          const nextIdx = getSceneIndexForProgress(p);
          if (nextIdx !== activeIdxRef.current) {
            setSceneIndex(nextIdx);
          }
        },
      });
    }, track);

    return () => ctx.revert();
  }, [reducedMotion, setSceneIndex]);

  // Jump cleanly to any stage (scrolls pinned track on desktop; updates progress directly on mobile)
  const handleJumpStage = useCallback(
    (idx) => {
      const target = EXPLODED_SCENES[idx];
      if (!target) return;
      setSceneIndex(idx);
      scrollProgressRef.current = target.progress;

      if (progressBarRef.current) {
        progressBarRef.current.style.transform = `scaleX(${Math.max(0.03, target.progress)})`;
      }
      if (progressPctRef.current) {
        progressPctRef.current.textContent = `${String(Math.round(target.progress * 100)).padStart(2, '0')}%`;
      }

      const track = trackRef.current;
      const isDesktop =
        typeof window !== 'undefined' &&
        typeof window.matchMedia === 'function' &&
        window.matchMedia('(min-width: 1024px)').matches;

      if (isDesktop && track) {
        const rect = track.getBoundingClientRect();
        const absTop = rect.top + window.scrollY;
        const scrollable = Math.max(0, track.offsetHeight - window.innerHeight);
        if (scrollable > 0) {
          window.scrollTo({
            top: absTop + scrollable * target.progress,
            behavior: reducedMotion ? 'auto' : 'smooth',
          });
        }
      }
    },
    [reducedMotion, setSceneIndex],
  );

  const total = EXPLODED_SCENES.length;
  const active = EXPLODED_SCENES[activeScene] || EXPLODED_SCENES[0];
  const goPrev = () => handleJumpStage((activeScene - 1 + total) % total);
  const goNext = () => handleJumpStage((activeScene + 1) % total);

  return (
    <section
      id="telemetry"
      ref={trackRef}
      className="relative z-10 bg-[#0B0A0A] border-b border-[#F3EDE6]/[0.10] lg:h-[460vh]"
    >
      {/* Pinned Desktop Stage (natural flow on mobile/tablet — zero scroll hijacking) */}
      <div className="lg:sticky lg:top-0 lg:h-screen flex items-center overflow-hidden py-16 lg:py-0">
        {/* Subtle controlled rose-copper ambient key glow */}
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0"
          style={{
            background:
              'radial-gradient(ellipse 46% 50% at calc(60% + var(--deck-p, 0) * 14%) calc(54% - var(--deck-p, 0) * 8%), rgba(212, 132, 106, 0.11) 0%, rgba(182, 108, 67, 0.04) 42%, transparent 72%)',
          }}
        />

        {/* Oversized stage numeral: decorative depth cue that changes with each stage */}
        <AnimatePresence mode="wait" initial={false}>
          <motion.span
            key={`ghost-${active.num}`}
            aria-hidden="true"
            initial={reducedMotion ? false : { opacity: 0, y: 24 }}
            animate={{ opacity: 1, y: 0 }}
            exit={reducedMotion ? undefined : { opacity: 0, y: -24 }}
            transition={{ duration: 0.45, ease: FLUID_EASE }}
            className="pointer-events-none select-none absolute left-[1.5%] top-[7%] hidden min-[1700px]:block font-mono font-bold leading-none text-[#F3EDE6]/[0.03] text-[11vw] tracking-[-0.06em]"
          >
            {active.num}
          </motion.span>
        </AnimatePresence>

        <div className="relative z-10 lp-container w-full">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 lg:gap-10 items-center">
            {/* Left Column (5 cols): Editorial Storytelling Annotations + 8-Stage Index */}
            <div className="lg:col-span-5 space-y-6">
              <div className="flex items-center justify-between gap-3">
                <span className="font-mono text-xs text-[#D4846A]">
                  Interactive WebGL Exploded View
                </span>
                <span className="font-mono text-[11px] text-[#9B938C] tabular-nums">
                  SCROLL <strong ref={progressPctRef} className="text-[#F3EDE6]">00%</strong>
                </span>
              </div>

              {/* Dynamic Editorial Stage Annotation (never covers the 3D instrument) */}
              <div className="min-h-[190px] sm:min-h-[205px]">
                <AnimatePresence mode="wait" initial={false}>
                  <motion.div
                    key={active.num}
                    initial={reducedMotion ? false : { opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={reducedMotion ? undefined : { opacity: 0, y: -8 }}
                    transition={{ duration: 0.26, ease: FLUID_EASE }}
                    className="space-y-3.5"
                  >
                    <div className="flex items-center gap-2.5 flex-wrap">
                      <span className="font-mono text-xs font-medium text-[#D4846A] tracking-[0.14em]">
                        {active.code}
                      </span>
                      <span className="font-mono text-xs px-2 py-0.5 rounded bg-[#161312] border border-[#F3EDE6]/[0.10] text-[#9B938C]">
                        {active.mechanicalState}
                      </span>
                    </div>

                    <h2 className="font-sans text-2xl sm:text-3xl lg:text-[34px] font-bold tracking-[-0.025em] leading-[1.12] text-[#F3EDE6]">
                      {active.title}
                    </h2>

                    <p className="font-sans text-sm sm:text-[15px] text-[#9B938C] leading-relaxed">
                      {active.desc}
                    </p>
                  </motion.div>
                </AnimatePresence>
              </div>

              {/* Clean 2x2 Architectural Spec Readout */}
              <div className="grid grid-cols-2 gap-3 pt-4 border-t border-[#F3EDE6]/[0.10]">
                {active.specs.map((st) => (
                  <div key={st.label} className="px-3.5 py-2.5 rounded-lg bg-[#161312] border border-[#F3EDE6]/[0.08]">
                    <span className="block text-xs text-[#9B938C]">
                      {st.label}
                    </span>
                    <span className="block font-mono text-xs font-semibold text-[#F3EDE6] mt-0.5">
                      {st.value}
                    </span>
                  </div>
                ))}
              </div>

              {/* Compact 8-Stage Selector Strip + Scroll Progress Hairline */}
              <div className="space-y-3 pt-2">
                <div className="relative w-full h-[2px] bg-[#F3EDE6]/[0.10] rounded-full">
                  <div className="absolute inset-0 rounded-full overflow-hidden">
                    <div
                      ref={progressBarRef}
                      className="h-full w-full bg-gradient-to-r from-[#B66C43] to-[#D4846A] will-change-transform"
                      style={{ transformOrigin: 'left center', transform: 'scaleX(0.05)' }}
                    />
                  </div>
                  {STAGE_BOUNDS.map((b) => (
                    <span
                      key={b}
                      aria-hidden="true"
                      className="absolute top-1/2 w-px h-2 -translate-y-1/2 bg-[#F3EDE6]/25"
                      style={{ left: `${b * 100}%` }}
                    />
                  ))}
                </div>

                <div className="flex items-center justify-between gap-2">
                  <div role="tablist" aria-label="Optical instrument exploded stages" className="flex items-center gap-1 sm:flex-wrap">
                    {EXPLODED_SCENES.map((s, idx) => {
                      const selected = idx === activeScene;
                      return (
                        <button
                          key={s.num}
                          type="button"
                          role="tab"
                          aria-selected={selected}
                          onClick={() => handleJumpStage(idx)}
                          className={`px-1.5 sm:px-2 py-1.5 rounded-md font-mono text-[11px] tabular-nums border transition-colors ${
                            selected
                              ? 'bg-[#201C19] border-[#D4846A]/65 text-[#F3EDE6]'
                              : 'bg-[#161312]/70 border-[#F3EDE6]/[0.08] text-[#9B938C] hover:text-[#F3EDE6] hover:border-[#F3EDE6]/20'
                          }`}
                        >
                          {s.num}
                        </button>
                      );
                    })}
                  </div>

                  <div className="flex items-center gap-1.5 flex-shrink-0">
                    <button
                      type="button"
                      onClick={goPrev}
                      aria-label="Previous stage"
                      className="w-8 h-8 rounded-md bg-[#161312] border border-[#F3EDE6]/[0.10] hover:border-[#D4846A]/60 text-[#F3EDE6] flex items-center justify-center transition-colors"
                    >
                      <ChevronLeft size={14} />
                    </button>
                    <button
                      type="button"
                      onClick={goNext}
                      aria-label="Next stage"
                      className="w-8 h-8 rounded-md bg-[#161312] border border-[#F3EDE6]/[0.10] hover:border-[#D4846A]/60 text-[#F3EDE6] flex items-center justify-center transition-colors"
                    >
                      <ChevronRight size={14} />
                    </button>
                  </div>
                </div>
              </div>
            </div>

            {/* Right Column (7 cols): Dominant Scroll-Controlled 8-Assembly 3D Exploded Instrument */}
            <div className="lg:col-span-7 relative">
              <div className="relative w-full h-[320px] sm:h-[420px] lg:h-[540px]">
                {/* Optical-instrument reticle corners */}
                {['top-0 left-0 border-t border-l', 'top-0 right-0 border-t border-r', 'bottom-0 left-0 border-b border-l', 'bottom-0 right-0 border-b border-r'].map((c) => (
                  <span key={c} aria-hidden="true" className={`pointer-events-none absolute w-4 h-4 border-[#D4846A]/50 ${c}`} />
                ))}
                <Suspense
                  fallback={
                    <img
                      src={PROOFYX_MEDIA.explodedSupporting.poster}
                      alt={PROOFYX_MEDIA.explodedSupporting.alt}
                      className="w-full h-full object-contain bg-[#0B0A0A] opacity-90 rounded-2xl"
                    />
                  }
                >
                  <ExplodedOpticalCore3D
                    progressRef={scrollProgressRef}
                    poster={PROOFYX_MEDIA.explodedSupporting.poster}
                  />
                </Suspense>

                {/* Minimal instrumentation index footer */}
                <div className="pointer-events-none absolute bottom-2 inset-x-2 flex items-center justify-between text-xs text-[#9B938C]">
                  <span className="hidden sm:inline">8-ASSEMBLY WEBGL OPTICAL AXIS</span>
                  <span className="text-[#D4846A]">
                    STAGE {active.num}/08 · {active.mechanicalState}
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
