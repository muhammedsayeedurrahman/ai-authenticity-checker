import React, { useEffect, useRef, useState } from 'react';

/**
 * Module-level registry of mounted films. Whenever one plays, films that are off screen are
 * paused to protect the decode budget; films sharing the viewport keep playing.
 */
const activeVideoElements = new Set();

const EDGE_FADE_MASK = 'radial-gradient(ellipse 50% 50% at 50% 50%, #000 58%, transparent 100%)';

// Share of an element's box currently inside the viewport (0..1)
function visibleFraction(el) {
  const r = el.getBoundingClientRect();
  const h = r.height || 1;
  const visible = Math.min(r.bottom, window.innerHeight || 900) - Math.max(r.top, 0);
  return Math.max(0, Math.min(1, visible / h));
}

// Pauses other films that are off screen; films sharing the viewport (2-up layouts) keep playing.
function claimSinglePlayback(currentEl) {
  activeVideoElements.forEach((el) => {
    if (el && el !== currentEl && !el.paused && typeof el.pause === 'function' && visibleFraction(el) === 0) {
      el.pause();
    }
  });
}

/**
 * Controlled, aspect-ratio-preserving cinematic video showcase for ProofyX
 * optical instrument films (16:9).
 *
 * Guarantees:
 * - Preserves the full 16:9 frame with zero stretching or cropping
 * - Off-screen films are paused whenever another film plays
 * - Lazy-loads below-the-fold footage via IntersectionObserver; eager optional for hero
 * - Auto-pauses when outside viewport or when browser tab is hidden
 * - Muted, playsInline, poster fallback, prefers-reduced-motion compliant
 * - Looping clips play without controls
 */
export default function CinematicInstrumentVideo({
  src,
  srcMobile,
  poster,
  alt = 'ProofyX precision optical forensic instrument',
  loop = true,
  eager = false,
  edgeFade = false,
  className = '',
}) {
  const wrapRef = useRef(null);
  const videoRef = useRef(null);
  const [shouldAttachSrc, setShouldAttachSrc] = useState(Boolean(eager));
  const [hasError, setHasError] = useState(false);

  const prefersReduced =
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Phones get the 720p derivative when one exists
  const isPhone =
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(max-width: 639px)').matches;
  const activeSrc = isPhone && srcMobile ? srcMobile : src;

  // Soft fade of the frame edges into Obsidian for clips shot on a non-obsidian backdrop
  const fadeStyle = edgeFade
    ? {
        WebkitMaskImage: EDGE_FADE_MASK,
        maskImage: EDGE_FADE_MASK,
      }
    : undefined;

  useEffect(() => {
    setHasError(false);
  }, [activeSrc]);

  // Register/unregister video element in the single-playback coordinator
  useEffect(() => {
    const v = videoRef.current;
    if (!v) return undefined;
    activeVideoElements.add(v);
    return () => {
      activeVideoElements.delete(v);
    };
  }, [shouldAttachSrc, prefersReduced, hasError]);

  // Visibility-based lazy attach + auto-play / auto-pause
  useEffect(() => {
    if (prefersReduced || hasError || typeof window === 'undefined') return undefined;
    const el = wrapRef.current;
    if (!el || typeof IntersectionObserver === 'undefined') {
      setShouldAttachSrc(true);
      return undefined;
    }

    const observer = new IntersectionObserver(
      ([entry]) => {
        const visible = Boolean(entry?.isIntersecting);
        if (visible) {
          setShouldAttachSrc(true);
          const v = videoRef.current;
          if (v && !document.hidden && typeof v.play === 'function') {
            if (v.ended) v.currentTime = 0;
            claimSinglePlayback(v);
            const p = v.play();
            if (p && typeof p.catch === 'function') p.catch(() => {});
          }
        } else {
          const v = videoRef.current;
          if (v && typeof v.pause === 'function') v.pause();
        }
      },
      { rootMargin: eager ? '0px' : '80px 0px', threshold: 0.35 },
    );

    observer.observe(el);

    const onVisibility = () => {
      const v = videoRef.current;
      if (!v) return;
      if (document.hidden && typeof v.pause === 'function') {
        v.pause();
      }
    };
    document.addEventListener('visibilitychange', onVisibility);

    return () => {
      observer.disconnect();
      document.removeEventListener('visibilitychange', onVisibility);
    };
  }, [prefersReduced, hasError, eager]);

  // Trigger initial playback once video mounts while visible
  const handleLoadedData = () => {
    if (prefersReduced || document.hidden) return;
    const el = wrapRef.current;
    const v = videoRef.current;
    if (!el || !v || typeof v.play !== 'function') return;
    if (visibleFraction(el) >= 0.35) {
      claimSinglePlayback(v);
      const p = v.play();
      if (p && typeof p.catch === 'function') p.catch(() => {});
    }
  };

  const renderVideo = !prefersReduced && !hasError && shouldAttachSrc && Boolean(activeSrc);

  // preload="none" never fires loadeddata, so start playback when the element mounts while in view
  useEffect(() => {
    if (renderVideo && !eager) handleLoadedData();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [renderVideo]);

  return (
    <div
      ref={wrapRef}
      className={`relative w-full aspect-video rounded-xl overflow-hidden bg-[#0B0A0A] shadow-[0_24px_64px_rgba(0,0,0,0.6)] select-none ${className}`}
    >
      {/* Guaranteed static 16:9 poster fallback (zero cropping) */}
      <img
        src={poster}
        alt={alt}
        loading={eager ? 'eager' : 'lazy'}
        decoding="async"
        className="absolute inset-0 w-full h-full object-contain bg-[#0B0A0A]"
        style={fadeStyle}
      />

      {renderVideo && (
        <video
          ref={videoRef}
          src={activeSrc}
          poster={poster}
          style={fadeStyle}
          muted
          playsInline
          loop={loop}
          preload={eager ? 'metadata' : 'none'}
          onLoadedData={handleLoadedData}
          onPlay={() => {
            if (videoRef.current) claimSinglePlayback(videoRef.current);
          }}
          onError={() => setHasError(true)}
          className="relative z-10 w-full h-full object-contain bg-[#0B0A0A]"
          aria-label={alt}
        />
      )}

      {/* Subtle edge vignette melting into Obsidian #0B0A0A without cropping frame edges */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 z-20"
        style={{
          background:
            'radial-gradient(ellipse 94% 94% at 50% 50%, transparent 68%, rgba(11,10,10,0.48) 100%)',
        }}
      />
    </div>
  );
}
