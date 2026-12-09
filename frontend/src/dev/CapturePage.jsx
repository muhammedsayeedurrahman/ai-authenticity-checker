import React, { useEffect, useRef, useState } from 'react';
import ExplodedOpticalCore3D from '../components/ExplodedOpticalCore3D';
import { CAPTURE_CLIPS } from './captureClips';

const SINK = 'http://127.0.0.1:5198';
const nextFrame = () => new Promise((r) => requestAnimationFrame(() => r()));

/**
 * Dev-only offline renderer: /__capture?clip=hero|exploded|decomposition|macro|profile.
 * Steps the 3D scene one deterministic frame at a time and POSTs PNGs to scripts/render_media.mjs.
 */
export default function CapturePage() {
  const captureRef = useRef({ p: 0, yaw: 0, dolly: 0 });
  const [status, setStatus] = useState('waiting');
  const clipName = new URLSearchParams(window.location.search).get('clip');

  useEffect(() => {
    const clip = CAPTURE_CLIPS[clipName];
    if (!clip) {
      setStatus(`unknown clip "${clipName}"`);
      return undefined;
    }
    let cancelled = false;
    (async () => {
      while (!captureRef.current.grab && !cancelled) await nextFrame();
      if (cancelled) return;
      for (let i = 0; i < clip.frames && !cancelled; i += 1) {
        const url = captureRef.current.grab(clip.at(i / clip.frames));
        const res = await fetch(`${SINK}/frame/${clipName}/${i}`, { method: 'POST', body: url });
        if (!res.ok) throw new Error(`sink rejected frame ${i}`);
        setStatus(`${clipName} ${i + 1}/${clip.frames}`);
      }
      if (cancelled) return;
      await fetch(`${SINK}/done/${clipName}`, { method: 'POST' });
      setStatus('done');
    })().catch((err) => setStatus(`error: ${err.message}`));
    return () => {
      cancelled = true;
    };
  }, [clipName]);

  return (
    <div style={{ background: '#0B0A0A', width: 1920, height: 1080, position: 'relative', overflow: 'hidden' }}>
      <div style={{ width: 1920, height: 1080 }}>
        <ExplodedOpticalCore3D captureRef={captureRef} interactiveParallax={false} />
      </div>
      <p data-status style={{ position: 'fixed', left: 0, top: 0, margin: 0, color: '#555', font: '12px monospace' }}>{status}</p>
    </div>
  );
}
