import React, { useCallback, useEffect, useRef } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { ChevronLeft, ChevronRight, Shield, Layers, Scan, Cpu, Scale, FileCheck2 } from 'lucide-react';

const STAGE_SPECS = [
  {
    icon: Shield,
    accentBar: 'from-[#D4846A] via-[#F3EDE6]/70 to-[#D4846A]',
    stats: [
      { label: 'Digest', value: 'SHA-256' },
      { label: 'Metadata', value: 'EXIF / C2PA' },
      { label: 'Storage', value: 'Temp RAM' },
      { label: 'Status', value: 'Ingested' },
    ],
  },
  {
    icon: Scan,
    accentBar: 'from-[#D4846A] via-[#9B938C]/60 to-[#F3EDE6]/70',
    stats: [
      { label: 'Streams', value: '4 Modalities' },
      { label: 'Chassis', value: 'Optical Scan' },
      { label: 'Fidelity', value: 'Native Resolution' },
      { label: 'Status', value: 'Locked' },
    ],
  },
  {
    icon: Layers,
    accentBar: 'from-[#F3EDE6]/80 via-[#D4846A] to-[#9B938C]/60',
    stats: [
      { label: 'Spatial', value: 'RGB + 2D FFT' },
      { label: 'Temporal', value: 'Keyframes' },
      { label: 'Acoustic', value: 'Mel / Waveform' },
      { label: 'Status', value: 'Separated' },
    ],
  },
  {
    icon: Cpu,
    accentBar: 'from-[#D4846A] via-[#D4846A]/70 to-[#F3EDE6]/60',
    stats: [
      { label: 'Vision', value: 'ViT · CLIP · DINO' },
      { label: 'Voice', value: 'Wav2Vec2' },
      { label: 'Document', value: 'ELA Screening' },
      { label: 'Status', value: 'Inspecting' },
    ],
  },
  {
    icon: Scale,
    accentBar: 'from-[#F3EDE6]/70 via-[#D4846A] to-[#D4846A]/80',
    stats: [
      { label: 'Fusion', value: 'Cross-Modal' },
      { label: 'Queue', value: 'Priority' },
      { label: 'Research', value: 'UNODC / BNS' },
      { label: 'Status', value: 'Correlated' },
    ],
  },
  {
    icon: FileCheck2,
    accentBar: 'from-[#D4846A] via-[#F3EDE6]/70 to-[#D4846A]',
    stats: [
      { label: 'Evidence', value: 'BSA §63 Ref' },
      { label: 'Filing', value: 'Worksheet' },
      { label: 'Audit', value: 'Logged' },
      { label: 'Status', value: 'Sealed' },
    ],
  },
];

const FLUID_EASE = [0.16, 1, 0.3, 1];

const STAGE_CARD_VARIANTS = {
  enter: (dir) => ({
    opacity: 0,
    y: dir >= 0 ? 18 : -18,
    scale: 0.985,
  }),
  center: {
    opacity: 1,
    y: 0,
    scale: 1,
    transition: {
      duration: 0.44,
      ease: FLUID_EASE,
    },
  },
  exit: (dir) => ({
    opacity: 0,
    y: dir >= 0 ? -14 : 14,
    scale: 0.988,
    transition: {
      duration: 0.28,
      ease: [0.4, 0, 1, 1],
    },
  }),
};

/**
 * Below-the-fold 2-column interactive ProofyX Core™ 6-stage showcase:
 * Gliding selector rail on the left + overlapping fluid smoked-glass detail card on the right.
 */
export default function ForensicStageDeck({ scenes, activeScene, onSelectScene }) {
  const total = scenes.length;
  const active = scenes[activeScene] || scenes[0];
  const spec = STAGE_SPECS[activeScene] || STAGE_SPECS[0];
  const ActiveIcon = spec.icon;

  const prevSceneRef = useRef(activeScene);
  const directionRef = useRef(1);
  if (prevSceneRef.current !== activeScene) {
    directionRef.current = activeScene > prevSceneRef.current ? 1 : -1;
  }
  useEffect(() => {
    prevSceneRef.current = activeScene;
  }, [activeScene]);

  const reducedMotion =
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const supportsInView = typeof IntersectionObserver !== 'undefined';

  const goPrev = useCallback(() => {
    onSelectScene((activeScene - 1 + total) % total);
  }, [activeScene, total, onSelectScene]);

  const goNext = useCallback(() => {
    onSelectScene((activeScene + 1) % total);
  }, [activeScene, total, onSelectScene]);

  const handleRailKeyDown = useCallback(
    (e) => {
      if (e.key === 'ArrowDown' || e.key === 'ArrowRight') {
        e.preventDefault();
        goNext();
      } else if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') {
        e.preventDefault();
        goPrev();
      }
    },
    [goNext, goPrev]
  );

  return (
    <section
      id="telemetry"
      className="relative bg-[#0B0A0A] py-20 lg:py-24 border-b border-[#F3EDE6]/[0.08] overflow-hidden"
    >
      {/* Subtle rose-copper ambient wash */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0"
        style={{
          background:
            'radial-gradient(circle 480px at 82% 24%, rgba(212, 132, 106, 0.08) 0%, transparent 70%)',
        }}
      />

      <motion.div
        initial={reducedMotion || !supportsInView ? false : { opacity: 0, y: 20 }}
        animate={!supportsInView ? { opacity: 1, y: 0 } : undefined}
        whileInView={supportsInView ? { opacity: 1, y: 0 } : undefined}
        viewport={{ once: true, amount: 0.16 }}
        transition={reducedMotion || !supportsInView ? { duration: 0 } : { duration: 0.65, ease: FLUID_EASE }}
        className="relative z-10 lp-container space-y-10"
      >
        {/* Section Heading + Prev/Next Step Controls */}
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
          <div className="max-w-2xl space-y-2.5">
            <p className="lp-font-mono text-[11px] uppercase tracking-[0.18em] text-[#D4846A]">
              Inside the Forensic Core · 06-Stage Pipeline
            </p>
            <h2 className="lp-font-ui text-3xl sm:text-4xl font-semibold tracking-[-0.025em] text-[#F3EDE6]">
              From raw upload to sealed, court-structured intelligence.
            </h2>
            <p className="text-sm text-[#9B938C] leading-relaxed">
              Inspect each stage of the ProofyX verification sequence. Every asset passes through cryptographic hashing, multi-band decomposition, independent neural inspection, and cross-modal correlation.
            </p>
          </div>

          <div className="flex items-center gap-2.5 flex-shrink-0">
            <button
              type="button"
              onClick={goPrev}
              aria-label="Previous pipeline stage"
              className="w-9 h-9 rounded-full lp-smoked-glass hover:border-[#D4846A]/60 text-[#F3EDE6] flex items-center justify-center transition-colors"
            >
              <ChevronLeft size={16} />
            </button>
            <span className="lp-font-mono text-xs text-[#9B938C] tabular-nums px-2">
              {active.num} / {String(total).padStart(2, '0')}
            </span>
            <button
              type="button"
              onClick={goNext}
              aria-label="Next pipeline stage"
              className="w-9 h-9 rounded-full lp-smoked-glass hover:border-[#D4846A]/60 text-[#F3EDE6] flex items-center justify-center transition-colors"
            >
              <ChevronRight size={16} />
            </button>
          </div>
        </div>

        {/* 2-Column Interactive Split: Gliding Selector Rail (Left) + Overlapping Smoked-Glass Card (Right) */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
          {/* Left: Stage Selector Rail with shared layoutId highlight */}
          <div
            role="tablist"
            aria-label="Forensic Core pipeline stages"
            onKeyDown={handleRailKeyDown}
            className="lg:col-span-5 flex flex-col gap-2.5"
          >
            {scenes.map((scene, idx) => {
              const isSelected = idx === activeScene;
              const ItemIcon = (STAGE_SPECS[idx] || STAGE_SPECS[0]).icon;
              return (
                <button
                  key={scene.num}
                  type="button"
                  role="tab"
                  aria-selected={isSelected}
                  onClick={() => onSelectScene(idx)}
                  className="relative group w-full text-left px-4 py-3.5 rounded-2xl border border-[#F3EDE6]/[0.08] bg-[#161312]/45 hover:bg-[#161312]/80 transition-colors flex items-center justify-between gap-3 overflow-hidden"
                >
                  {isSelected && (
                    <motion.span
                      layoutId="forensic-stage-active-pill"
                      transition={
                        reducedMotion
                          ? { duration: 0 }
                          : { type: 'spring', stiffness: 320, damping: 32, mass: 0.8 }
                      }
                      aria-hidden="true"
                      className="pointer-events-none absolute inset-0 rounded-2xl bg-[#161312] border border-[#D4846A]/80 shadow-[0_0_26px_rgba(212,132,106,0.14)]"
                    />
                  )}

                  <div className="relative z-10 flex items-center gap-3.5 min-w-0">
                    <span
                      className={`w-8 h-8 rounded-lg flex items-center justify-center border flex-shrink-0 transition-colors duration-300 ${
                        isSelected
                          ? 'bg-[#D4846A]/15 border-[#D4846A]/60 text-[#D4846A]'
                          : 'bg-[#0B0A0A]/80 border-[#F3EDE6]/[0.08] text-[#9B938C] group-hover:text-[#F3EDE6]'
                      }`}
                    >
                      <ItemIcon size={15} />
                    </span>
                    <div className="min-w-0">
                      <span
                        className={`block lp-font-mono text-[10px] tracking-[0.14em] uppercase transition-colors duration-300 ${
                          isSelected ? 'text-[#D4846A]' : 'text-[#9B938C]'
                        }`}
                      >
                        Stage {scene.num}
                      </span>
                      <p
                        className={`lp-font-ui text-sm font-semibold transition-colors duration-300 ${
                          isSelected ? 'text-[#F3EDE6]' : 'text-[#F3EDE6]/80 group-hover:text-[#F3EDE6]'
                        }`}
                      >
                        {scene.title}
                      </p>
                    </div>
                  </div>

                  <span
                    className={`relative z-10 lp-font-mono text-[11px] tabular-nums px-2.5 py-1 rounded-full border flex-shrink-0 transition-colors duration-300 ${
                      isSelected
                        ? 'bg-[#D4846A]/15 border-[#D4846A]/50 text-[#F3EDE6]'
                        : 'bg-[#0B0A0A]/60 border-[#F3EDE6]/[0.08] text-[#9B938C]'
                    }`}
                  >
                    {scene.range}
                  </span>
                </button>
              );
            })}
          </div>

          {/* Right: Full-Width Smoked-Glass Detail Card (overlapping cross-glide, no dead-air wait) */}
          <div className="lg:col-span-7 relative flex">
            <div className="relative w-full rounded-2xl lp-smoked-glass border border-[#D4846A]/50 overflow-hidden shadow-[0_24px_56px_rgba(0,0,0,0.65)] flex flex-col justify-between">
              {/* Continuous Stage Progress Bar */}
              <div className="w-full h-[2px] bg-[#F3EDE6]/[0.06] overflow-hidden">
                <motion.div
                  animate={{ scaleX: (activeScene + 1) / total }}
                  transition={reducedMotion ? { duration: 0 } : { duration: 0.5, ease: FLUID_EASE }}
                  style={{ transformOrigin: 'left center', willChange: 'transform' }}
                  className="w-full h-full bg-gradient-to-r from-[#D4846A]/70 via-[#D4846A] to-[#F3EDE6]"
                />
              </div>

              <AnimatePresence mode="popLayout" custom={directionRef.current} initial={false}>
                <motion.div
                  key={active.num}
                  custom={directionRef.current}
                  variants={reducedMotion ? undefined : STAGE_CARD_VARIANTS}
                  initial={reducedMotion ? false : 'enter'}
                  animate="center"
                  exit={reducedMotion ? undefined : 'exit'}
                  style={{ willChange: 'transform, opacity' }}
                  className="p-6 sm:p-8 flex-1 flex flex-col justify-between gap-6"
                >
                  {/* Card Header */}
                  <div className="space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <div className="flex items-center gap-3">
                        <span className="w-10 h-10 rounded-xl bg-[#0B0A0A] border border-[#D4846A]/55 text-[#D4846A] flex items-center justify-center flex-shrink-0">
                          <ActiveIcon size={18} />
                        </span>
                        <div>
                          <p className="lp-font-mono text-[10.5px] uppercase tracking-[0.18em] text-[#D4846A]">
                            {active.label}
                          </p>
                          <h3 className="lp-font-ui text-2xl sm:text-[28px] font-semibold tracking-[-0.02em] text-[#F3EDE6]">
                            {active.title}
                          </h3>
                        </div>
                      </div>

                      <div className="flex items-center gap-2">
                        <span className="lp-font-mono text-[11px] px-3 py-1 rounded-full bg-[#0B0A0A]/80 border border-[#D4846A]/45 text-[#F3EDE6] tabular-nums">
                          {active.range}
                        </span>
                        <span className="lp-font-mono text-[11px] font-semibold px-3 py-1 rounded-full bg-[#F3EDE6] text-[#0B0A0A] tabular-nums">
                          {active.num}/{String(total).padStart(2, '0')}
                        </span>
                      </div>
                    </div>

                    {/* Narrative Description — full readability, zero clamping */}
                    <p className="text-sm sm:text-[15px] text-[#9B938C] leading-relaxed rounded-xl bg-[#0B0A0A]/70 border border-[#F3EDE6]/[0.08] px-4 py-3.5">
                      {active.desc}
                    </p>
                  </div>

                  {/* Expanded 2x2 Telemetry Metadata Cells — staggered micro-entrance, zero ellipsis */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    {spec.stats.map((st, idx) => (
                      <motion.div
                        key={st.label}
                        initial={reducedMotion ? false : { opacity: 0, y: 6 }}
                        animate={{ opacity: 1, y: 0 }}
                        transition={
                          reducedMotion
                            ? { duration: 0 }
                            : { duration: 0.34, delay: 0.04 + idx * 0.035, ease: FLUID_EASE }
                        }
                        className="flex items-center justify-between gap-4 px-4 py-3.5 rounded-xl bg-[#0B0A0A]/85 border border-[#F3EDE6]/[0.08]"
                      >
                        <span className="lp-font-mono text-[11px] uppercase tracking-[0.14em] text-[#9B938C] flex-shrink-0">
                          {st.label}
                        </span>
                        <span className="lp-font-mono text-xs sm:text-[13px] font-semibold text-[#F3EDE6] text-right whitespace-normal break-words">
                          {st.value}
                        </span>
                      </motion.div>
                    ))}
                  </div>

                  {/* Card Footer: Brand Stamp + Interactive Dot Stepper */}
                  <div className="flex flex-wrap items-center justify-between gap-3 pt-4 border-t border-[#F3EDE6]/[0.08]">
                    <span className="lp-font-mono text-[10.5px] tracking-[0.18em] uppercase text-[#D4846A]">
                      PROOFYX CORE™ · STAGE TELEMETRY
                    </span>
                    <div className="flex items-center gap-1.5">
                      {scenes.map((scene, idx) => {
                        const dotActive = idx === activeScene;
                        return (
                          <button
                            key={scene.num}
                            type="button"
                            onClick={() => onSelectScene(idx)}
                            aria-label={`Select Stage ${scene.num}: ${scene.title}`}
                            className={`h-1.5 rounded-full transition-all duration-300 ease-out ${
                              dotActive ? 'w-7 bg-[#D4846A]' : 'w-2 bg-[#F3EDE6]/20 hover:bg-[#D4846A]/60'
                            }`}
                          />
                        );
                      })}
                    </div>
                  </div>
                </motion.div>
              </AnimatePresence>
            </div>
          </div>
        </div>
      </motion.div>
    </section>
  );
}
