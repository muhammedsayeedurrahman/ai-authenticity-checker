import React, { lazy, Suspense } from 'react';
import SnakeLoader from './SnakeLoader';
import { PROOFYX_MEDIA } from '../data/mediaLibrary';

const OpticalInstrument3D = lazy(() => import('./OpticalInstrument3D'));

/**
 * Unified Obsidian + Burnished Copper / Champagne-Gold Optical Standby Panel
 * for all forensic analysis stations (Image, Video, Audio, Document).
 * Uses a seamless transparent WebGL viewport (no harsh black box) and bold
 * Manrope typography aligned with ProofyX's design system.
 */
export default function AnalysisStandbyPanel({
  isAnalyzing = false,
  analyzingTitle,
  readyTitle,
  description,
  stageIndex = 3,
  eyebrow = 'OPTICAL EVIDENCE CONSOLE · STANDBY',
  capabilities = [],
}) {
  return (
    <div className="card relative min-h-[520px] flex flex-col items-center justify-center text-center p-6 sm:p-8 overflow-hidden">
      {/* Subtle studio ambient glow behind the 3D optical instrument */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0"
        style={{
          background:
            'radial-gradient(ellipse 65% 48% at 50% 34%, rgba(229, 180, 91, 0.08) 0%, rgba(216, 154, 123, 0.04) 40%, transparent 72%)',
        }}
      />

      {/* Precision optical viewfinder corners */}
      <span className="hud-corner top-3.5 left-3.5 border-t-2 border-l-2 rounded-tl" aria-hidden="true" />
      <span className="hud-corner top-3.5 right-3.5 border-t-2 border-r-2 rounded-tr" aria-hidden="true" />
      <span className="hud-corner bottom-3.5 left-3.5 border-b-2 border-l-2 rounded-bl" aria-hidden="true" />
      <span className="hud-corner bottom-3.5 right-3.5 border-b-2 border-r-2 rounded-br" aria-hidden="true" />

      <div className="w-full max-w-xl space-y-5 relative z-10">
        {/* Eyebrow status line */}
        <div className="inline-flex items-center gap-2 text-xs text-[#E5B45B]">
          <span className="w-1.5 h-1.5 rounded-full bg-[#E5B45B]" />
          <span>{isAnalyzing ? 'ACTIVE FORENSIC EXECUTION' : eyebrow}</span>
        </div>

        {/* Visual Focal Point: Seamless 3D Optical Instrument on Standby, Copper SnakeLoader when Analyzing */}
        {isAnalyzing ? (
          <div className="h-[230px] flex items-center justify-center rounded-xl bg-bg-inset/70 border border-border-dim">
            <SnakeLoader
              width={9}
              speed={90}
              playing
              snakeColor="#D89A7B"
              appleColor="#F3EEE5"
              className="gap-[3px]"
              dotClassName="size-2 rounded-[2px]"
            />
          </div>
        ) : (
          <div className="relative h-[250px] sm:h-[280px] w-full overflow-hidden">
            <Suspense
              fallback={
                <img
                  src={PROOFYX_MEDIA.hero.poster}
                  alt={PROOFYX_MEDIA.hero.alt}
                  className="w-full h-full object-contain bg-[#0B0A0A] opacity-90 rounded-xl"
                />
              }
            >
              <OpticalInstrument3D activeStage={stageIndex} poster={PROOFYX_MEDIA.hero.poster} />
            </Suspense>
          </div>
        )}

        {/* Editorial headline & Crisp Supporting Copy */}
        <div className="space-y-2">
          <h3 className="font-sans text-2xl sm:text-[28px] font-bold tracking-[-0.025em] text-text-1 leading-[1.12]">
            {isAnalyzing ? analyzingTitle : readyTitle}
          </h3>
          <p className="font-sans text-xs sm:text-sm text-text-2 leading-relaxed max-w-md mx-auto">
            {description}
          </p>
        </div>

        {/* Structured Capability Plates */}
        {capabilities.length > 0 && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2 text-left">
            {capabilities.map(({ icon: CapIcon, title, desc }) => (
              <div
                key={title}
                className="relative p-3.5 rounded-xl bg-bg-inset/80 border border-border-dim hover:border-border-glow transition-colors overflow-hidden"
              >
                <div className="font-sans text-xs font-semibold text-text-1 mb-1 flex items-center gap-1.5">
                  {CapIcon && <CapIcon size={13} className="text-accent flex-shrink-0" />}
                  <span>{title}</span>
                </div>
                <p className="text-[11.5px] text-text-2 leading-relaxed">{desc}</p>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
