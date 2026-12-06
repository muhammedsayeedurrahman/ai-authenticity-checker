import React, { useCallback, useState } from 'react';
import { motion } from 'framer-motion';
import { ChevronLeft, ChevronRight, Shield, Layers, Scan, Cpu, Scale, FileCheck2 } from 'lucide-react';

const STAGE_SPECS = [
  {
    icon: Shield,
    accentFrame: 'from-[#E7B49A] via-[#A66B4F] to-[#D89A7B]',
    stats: [
      { label: 'Digest', value: 'SHA-256' },
      { label: 'Metadata', value: 'EXIF / C2PA' },
      { label: 'Storage', value: 'Temp RAM' },
      { label: 'Status', value: 'Ingested' },
    ],
  },
  {
    icon: Scan,
    accentFrame: 'from-[#D89A7B] via-[#8F2D2D] to-[#E7B49A]',
    stats: [
      { label: 'Streams', value: '4 Modalities' },
      { label: 'Chassis', value: 'Optical Scan' },
      { label: 'Fidelity', value: 'Native Res' },
      { label: 'Status', value: 'Locked' },
    ],
  },
  {
    icon: Layers,
    accentFrame: 'from-[#F3EEE5] via-[#8F877D] to-[#D89A7B]',
    stats: [
      { label: 'Spatial', value: 'RGB + 2D FFT' },
      { label: 'Temporal', value: 'Keyframes' },
      { label: 'Acoustic', value: 'Mel / Wave' },
      { label: 'Status', value: 'Separated' },
    ],
  },
  {
    icon: Cpu,
    accentFrame: 'from-[#D45B54] via-[#8F2D2D] to-[#D89A7B]',
    stats: [
      { label: 'Vision', value: 'ViT · CLIP' },
      { label: 'Voice', value: 'Wav2Vec2' },
      { label: 'Document', value: 'ELA Screen' },
      { label: 'Status', value: 'Inspecting' },
    ],
  },
  {
    icon: Scale,
    accentFrame: 'from-[#E7B49A] via-[#D89A7B] to-[#8F2D2D]',
    stats: [
      { label: 'Fusion', value: 'Cross-Modal' },
      { label: 'Queue', value: 'Priority' },
      { label: 'Research', value: 'UNODC / BNS' },
      { label: 'Status', value: 'Correlated' },
    ],
  },
  {
    icon: FileCheck2,
    accentFrame: 'from-[#E7B49A] via-[#5FA382] to-[#D89A7B]',
    stats: [
      { label: 'Evidence', value: 'BSA §63 Ref' },
      { label: 'Filing', value: 'Worksheet' },
      { label: 'Audit', value: 'Logged' },
      { label: 'Status', value: 'Sealed' },
    ],
  },
];

/** Compute shortest signed circular offset (-2, -1, 0, +1, +2, +3) */
function circularOffset(index, active, total) {
  let diff = index - active;
  if (diff > total / 2) diff -= total;
  if (diff < -total / 2) diff += total;
  return diff;
}

/**
 * 3D Fanned Collector-Style Stage Deck (inspired by trek.cards, styled in ProofyX
 * Royal Obsidian, Burnished Antique Gold & Deep Royal Burgundy).
 */
export default function ForensicStageDeck({
  scenes,
  activeScene,
  progressBarRef,
  onSelectScene,
}) {
  const [tilt, setTilt] = useState({ rx: 0, ry: 0, gx: 50, gy: 50, hovering: false });

  const handleCardPointerMove = useCallback((e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const px = (e.clientX - rect.left) / rect.width;
    const py = (e.clientY - rect.top) / rect.height;
    setTilt({
      rx: (0.5 - py) * 11,
      ry: (px - 0.5) * 11,
      gx: px * 100,
      gy: py * 100,
      hovering: true,
    });
  }, []);

  const handleCardPointerLeave = useCallback(() => {
    setTilt({ rx: 0, ry: 0, gx: 50, gy: 50, hovering: false });
  }, []);

  const total = scenes.length;
  const goPrev = () => onSelectScene((activeScene - 1 + total) % total);
  const goNext = () => onSelectScene((activeScene + 1) % total);

  return (
    <div className="pt-3 border-t border-[#F8F6F0]/[0.08] space-y-3">
      {/* 3D Fanned Card Stage */}
      <div
        className="relative h-[276px] sm:h-[286px] w-full flex items-center justify-center overflow-visible"
        style={{ perspective: '1200px' }}
      >
        {scenes.map((scene, idx) => {
          const offset = circularOffset(idx, activeScene, total);
          const absOff = Math.abs(offset);
          const isActive = offset === 0;
          const isVisible = absOff <= 2;
          const spec = STAGE_SPECS[idx] || STAGE_SPECS[0];
          const Icon = spec.icon;

          // Fanned 3D card positions (clean spread that stays centered inside column)
          const x = offset === 0 ? 0 : offset * (absOff === 1 ? 56 : 90);
          const y = absOff === 0 ? 0 : absOff === 1 ? 10 : 18;
          const rotateZ = offset === 0 ? 0 : offset * (absOff === 1 ? 7.5 : 13);
          const scale = absOff === 0 ? 1 : absOff === 1 ? 0.89 : 0.78;
          const opacity = !isVisible ? 0 : absOff === 0 ? 1 : absOff === 1 ? 0.60 : 0.22;
          const zIndex = 30 - absOff * 10;

          return (
            <motion.div
              key={scene.num}
              initial={false}
              animate={{
                x,
                y,
                rotateZ,
                scale,
                opacity,
                rotateX: isActive ? tilt.rx : 0,
                rotateY: isActive ? tilt.ry : offset * -8,
              }}
              transition={{
                type: 'spring',
                stiffness: 250,
                damping: 26,
                mass: 0.9,
              }}
              style={{
                zIndex,
                transformStyle: 'preserve-3d',
                pointerEvents: isVisible ? 'auto' : 'none',
              }}
              onClick={() => {
                if (!isActive) onSelectScene(idx);
              }}
              onPointerMove={isActive ? handleCardPointerMove : undefined}
              onPointerLeave={isActive ? handleCardPointerLeave : undefined}
              role="button"
              tabIndex={isVisible ? 0 : -1}
              aria-label={`Stage ${scene.num}: ${scene.title} (${scene.range})`}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  onSelectScene(idx);
                }
              }}
              className={`absolute w-[262px] sm:w-[292px] rounded-[14px] p-[2.5px] bg-gradient-to-br ${spec.accentFrame} select-none ${
                isActive ? 'cursor-default' : 'cursor-pointer'
              }`}
            >
              {/* Inner Carbon Collector Card Body */}
              <div
                className="relative rounded-[12px] bg-gradient-to-b from-[#171615] via-[#10100F] to-[#0A0A09] p-4 flex flex-col justify-between h-[252px] sm:h-[262px] overflow-hidden"
                style={{
                  boxShadow: isActive
                    ? '0 24px 48px -10px rgba(0, 0, 0, 0.92), inset 0 1px 0 rgba(243, 238, 229, 0.14)'
                    : '0 14px 28px -8px rgba(0, 0, 0, 0.80)',
                }}
              >
                {/* Live pointer-tracking rose-copper foil sheen on active card */}
                {isActive && (
                  <div
                    aria-hidden="true"
                    className="pointer-events-none absolute inset-0 transition-opacity duration-200"
                    style={{
                      opacity: tilt.hovering ? 0.30 : 0.12,
                      background: `radial-gradient(circle 160px at ${tilt.gx}% ${tilt.gy}%, rgba(243,238,229,0.45), rgba(216,154,123,0.24) 45%, transparent 75%)`,
                      mixBlendMode: 'screen',
                    }}
                  />
                )}

                {/* Card Header: Title + Crimson Range Pill */}
                <div className="relative z-10 flex items-start justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="w-6 h-6 rounded-md bg-[#0A0A09] border border-[#D89A7B]/45 text-[#E7B49A] flex items-center justify-center flex-shrink-0">
                      <Icon size={13} />
                    </span>
                    <h3 className="lp-font-ui text-[16px] leading-tight font-semibold text-[#F3EEE5] truncate">
                      {scene.title}
                    </h3>
                  </div>
                  <span className="px-2 py-0.5 rounded-full bg-[#8F2D2D]/85 text-[#F3EEE5] font-mono text-[9.5px] tracking-wider flex-shrink-0 border border-[#D45B54]/40 tabular-nums">
                    {scene.range}
                  </span>
                </div>

                {/* Recessed Narrative Description */}
                <p className="relative z-10 lp-font-ui text-[11.5px] text-[#C5BFB5] leading-snug line-clamp-3 my-2 px-2.5 py-2 rounded-lg bg-[#090908]/80 border border-[#F3EEE5]/[0.08]">
                  {scene.desc}
                </p>

                {/* 2x2 Structured Forensic Telemetry Cells (trek.cards stat layout) */}
                <div className="relative z-10 grid grid-cols-2 gap-1.5">
                  {spec.stats.map((st) => (
                    <div
                      key={st.label}
                      className="flex items-center justify-between gap-1.5 px-2.5 py-1.5 rounded-md bg-[#131312]/90 border border-[#F3EEE5]/[0.08]"
                    >
                      <span className="text-[9.5px] font-mono uppercase tracking-wider text-[#7D776F]">
                        {st.label}
                      </span>
                      <span className="text-[10.5px] font-mono font-semibold text-[#F3EEE5] truncate">
                        {st.value}
                      </span>
                    </div>
                  ))}
                </div>

                {/* Card Footer: Brand Stamp + Embossed Serial Badge */}
                <div className="relative z-10 flex items-center justify-between pt-2 mt-1.5 border-t border-[#F3EEE5]/[0.08]">
                  <span className="text-[9px] font-mono tracking-[0.14em] uppercase text-[#D89A7B]">
                    PROOFYX CORE™
                  </span>
                  <span className="px-2 py-0.5 rounded-full bg-[#F3EEE5] text-[#080808] font-mono text-[9.5px] font-bold tracking-wider">
                    {scene.num}/06
                  </span>
                </div>
              </div>
            </motion.div>
          );
        })}
      </div>

      {/* Compact Deck Controls + Rose-Copper Scroll Progress */}
      <div className="flex items-center justify-between gap-3 pt-1">
        <button
          type="button"
          onClick={goPrev}
          aria-label="Previous stage"
          className="w-7 h-7 rounded-full bg-[#121211] border border-[#F3EEE5]/[0.12] hover:border-[#D89A7B] text-[#F3EEE5] flex items-center justify-center transition-colors"
        >
          <ChevronLeft size={14} />
        </button>

        <div className="flex-1 flex flex-col items-center gap-1.5">
          <div className="flex items-center gap-1.5">
            {scenes.map((scene, idx) => {
              const active = idx === activeScene;
              return (
                <button
                  key={scene.num}
                  type="button"
                  onClick={() => onSelectScene(idx)}
                  aria-label={`Jump to Stage ${scene.num}: ${scene.title}`}
                  className={`h-1.5 rounded-full transition-all ${
                    active ? 'w-6 bg-[#D89A7B]' : 'w-1.5 bg-[#F3EEE5]/20 hover:bg-[#D89A7B]/60'
                  }`}
                />
              );
            })}
          </div>
          <div className="w-full max-w-[200px] h-[2px] bg-[#F3EEE5]/[0.08] rounded-full overflow-hidden">
            <div
              ref={progressBarRef}
              className="h-full bg-[#D89A7B] will-change-[width]"
              style={{ width: '4%' }}
            />
          </div>
        </div>

        <button
          type="button"
          onClick={goNext}
          aria-label="Next stage"
          className="w-7 h-7 rounded-full bg-[#121211] border border-[#F3EEE5]/[0.12] hover:border-[#D89A7B] text-[#F3EEE5] flex items-center justify-center transition-colors"
        >
          <ChevronRight size={14} />
        </button>
      </div>
    </div>
  );
}
