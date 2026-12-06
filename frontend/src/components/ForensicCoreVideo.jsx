import React, { useEffect, useRef, useState } from 'react';

function clamp01(v) {
  return Math.max(0, Math.min(1, v));
}

const LIGHT_MOTES = [
  { left: '58%', top: '28%', size: 2.5, delay: '0s', duration: '6.5s' },
  { left: '66%', top: '42%', size: 2, delay: '1.2s', duration: '8.2s' },
  { left: '74%', top: '24%', size: 3, delay: '2.1s', duration: '7.4s' },
  { left: '81%', top: '38%', size: 2, delay: '0.6s', duration: '9.1s' },
  { left: '62%', top: '61%', size: 2.5, delay: '3.0s', duration: '7.8s' },
  { left: '71%', top: '53%', size: 2, delay: '1.8s', duration: '6.9s' },
  { left: '86%', top: '47%', size: 2.5, delay: '2.6s', duration: '8.6s' },
  { left: '52%', top: '36%', size: 2, delay: '0.9s', duration: '7.1s' },
];

/**
 * Full-bleed continuous looping 3D Forensic Core background video enhanced with
 * volumetric rose-copper & champagne-ivory optical refraction beams inspired by
 * the ProofyX Optical Prism theme.
 */
export default function ForensicCoreVideo({
  progressRef,
  background = false,
  src = '/forensic-core-hero.mp4?v=2',
  poster = '/forensic-core-poster.jpg?v=2',
}) {
  const videoRef = useRef(null);
  const stageRef = useRef(null);
  const beamGroupRef = useRef(null);
  const sheenRef = useRef(null);
  const [loopFading, setLoopFading] = useState(false);

  useEffect(() => {
    const video = videoRef.current;
    if (!video || typeof window === 'undefined') return undefined;

    const hasMatchMedia = typeof window.matchMedia === 'function';
    const prefersReduced = hasMatchMedia
      ? window.matchMedia('(prefers-reduced-motion: reduce)').matches
      : false;

    if (prefersReduced) {
      if (typeof video.pause === 'function') video.pause();
      try {
        video.currentTime = 0;
      } catch {
        // Ignore seek before metadata
      }
      return undefined;
    }

    // Continuous ambient background playback
    video.loop = true;
    const tryPlay = () => {
      if (typeof video.play === 'function') {
        const playPromise = video.play();
        if (playPromise && typeof playPromise.catch === 'function') {
          playPromise.catch(() => {});
        }
      }
    };

    let duration = 0;
    const onLoadedMetadata = () => {
      duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0;
      tryPlay();
    };

    const onTimeUpdate = () => {
      if (!duration) return;
      const remaining = duration - video.currentTime;
      setLoopFading(remaining <= 0.35);
    };

    video.addEventListener('loadedmetadata', onLoadedMetadata);
    video.addEventListener('timeupdate', onTimeUpdate);

    if (video.readyState >= 1) {
      onLoadedMetadata();
    } else {
      tryPlay();
    }

    // Smooth scroll-linked camera dolly + volumetric prism beam refraction
    let rafId = 0;
    let lerpedProgress = clamp01(progressRef?.current ?? 0);
    let lastFrameMs = performance.now();

    const tick = (now) => {
      rafId = requestAnimationFrame(tick);
      if (document.hidden) {
        lastFrameMs = now;
        return;
      }

      const dt = Math.min(0.05, Math.max(0.001, (now - lastFrameMs) / 1000));
      lastFrameMs = now;

      const targetP = clamp01(progressRef?.current ?? 0);
      const alpha = 1 - Math.exp(-dt * 7.5);
      lerpedProgress += (targetP - lerpedProgress) * alpha;

      const stageEl = stageRef.current;
      if (stageEl) {
        const dollyScale = 1.03 + Math.sin(lerpedProgress * Math.PI) * 0.055;
        const panX = (lerpedProgress - 0.5) * -2.2;
        const panY = (0.5 - lerpedProgress) * 1.6;
        stageEl.style.transform = `translate3d(${panX.toFixed(2)}%, ${panY.toFixed(2)}%, 0) scale(${dollyScale.toFixed(4)})`;
      }

      const beamEl = beamGroupRef.current;
      if (beamEl) {
        const rot = -6 + lerpedProgress * 14;
        const shiftY = (lerpedProgress - 0.5) * -6;
        beamEl.style.transform = `translate3d(0, ${shiftY.toFixed(2)}%, 0) rotate(${rot.toFixed(2)}deg)`;
      }

      const sheenEl = sheenRef.current;
      if (sheenEl) {
        const sweepX = -45 + lerpedProgress * 190;
        const sheenOpacity = 0.06 + Math.sin(lerpedProgress * Math.PI) * 0.18;
        sheenEl.style.transform = `translateX(${sweepX.toFixed(1)}%) skewX(-18deg)`;
        sheenEl.style.opacity = sheenOpacity.toFixed(3);
      }
    };

    rafId = requestAnimationFrame(tick);

    return () => {
      cancelAnimationFrame(rafId);
      video.removeEventListener('loadedmetadata', onLoadedMetadata);
      video.removeEventListener('timeupdate', onTimeUpdate);
    };
  }, [progressRef]);

  const wrapperClass = background
    ? 'absolute inset-0 w-full h-full bg-[#080808] overflow-hidden select-none pointer-events-none'
    : 'relative w-full aspect-video bg-[#080808] overflow-hidden select-none';

  return (
    <div className={wrapperClass} aria-hidden={background ? 'true' : undefined}>
      {/* Looping 1080p 3D Forensic Core graded to Matte Obsidian Carbon */}
      <div
        ref={stageRef}
        className="w-full h-full will-change-transform"
        style={{
          transformOrigin: '62% 50%',
          filter: 'saturate(0.72) sepia(0.16) contrast(1.16) brightness(0.76)',
        }}
      >
        <video
          ref={videoRef}
          src={src}
          poster={poster}
          autoPlay
          loop
          muted
          playsInline
          preload="auto"
          className={`w-full h-full object-cover object-center transition-opacity duration-300 ${
            loopFading ? 'opacity-80' : 'opacity-100'
          }`}
          aria-label="ProofyX 3D Forensic Evidence Core looping background"
        />
      </div>

      {/* Volumetric Rose-Copper & Champagne-Ivory Prism Refraction Beams */}
      <div
        ref={beamGroupRef}
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 will-change-transform"
        style={{ transformOrigin: '65% 42%' }}
      >
        {/* Primary Rose-Copper diagonal light beam */}
        <div
          className="lp-beam-copper absolute -left-[12%] top-[36%] w-[135%] h-[130px] sm:h-[175px]"
          style={{ transform: 'rotate(-21deg)' }}
        />
        {/* Secondary Champagne-Ivory refracted ray */}
        <div
          className="lp-beam-ivory absolute left-[18%] top-[28%] w-[110%] h-[90px] sm:h-[125px]"
          style={{ transform: 'rotate(-10deg)' }}
        />
        {/* Crisp warm specular core flare at prism focal point */}
        <div
          className="absolute left-[56%] top-[36%] w-[320px] h-[320px] -translate-x-1/2 -translate-y-1/2 rounded-full"
          style={{
            background:
              'radial-gradient(circle, rgba(248, 241, 228, 0.24) 0%, rgba(216, 154, 123, 0.14) 36%, transparent 70%)',
            mixBlendMode: 'screen',
          }}
        />
      </div>

      {/* Subtle suspended optical motes inside the refracted beam */}
      <div aria-hidden="true" className="pointer-events-none absolute inset-0">
        {LIGHT_MOTES.map((m, idx) => (
          <span
            key={idx}
            className="absolute rounded-full bg-[#F3EEE5]"
            style={{
              left: m.left,
              top: m.top,
              width: `${m.size}px`,
              height: `${m.size}px`,
              boxShadow: '0 0 8px rgba(216, 154, 123, 0.85)',
              animation: `lp-mote-float ${m.duration} ease-in-out ${m.delay} infinite`,
            }}
          />
        ))}
      </div>

      {/* Scroll-driven optical copper-ivory sheen */}
      <div
        ref={sheenRef}
        aria-hidden="true"
        className="pointer-events-none absolute inset-y-0 w-1/3 opacity-0 will-change-transform"
        style={{
          background:
            'linear-gradient(90deg, transparent 0%, rgba(216,154,123,0.28) 45%, rgba(243,238,229,0.20) 55%, transparent 100%)',
          mixBlendMode: 'screen',
        }}
      />

      {/* Obsidian Carbon Readability & Edge-Blending Vignette */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0"
        style={{
          background: background
            ? 'linear-gradient(90deg, rgba(8,8,8,0.92) 0%, rgba(8,8,8,0.74) 38%, rgba(8,8,8,0.24) 68%, rgba(8,8,8,0.58) 100%)'
            : 'radial-gradient(ellipse 82% 82% at 50% 50%, transparent 52%, #080808 100%)',
        }}
      />
      {background && (
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0"
          style={{
            background:
              'linear-gradient(180deg, rgba(8,8,8,0.76) 0%, rgba(8,8,8,0.08) 22%, rgba(8,8,8,0.12) 76%, rgba(8,8,8,0.96) 100%)',
          }}
        />
      )}
    </div>
  );
}
