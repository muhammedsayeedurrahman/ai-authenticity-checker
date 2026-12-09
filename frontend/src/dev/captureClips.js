/**
 * Camera/kinematic paths for the offline-rendered ProofyX films.
 * Each clip maps t in [0, 1) to { p, yaw, dolly, x, y } for ExplodedOpticalCore3D's capture mode.
 * Every path returns to its start pose at t = 1 so the clip loops without a visible jump.
 */
const FPS = 24;
const loop = (t) => Math.sin(Math.PI * t) ** 2; // 0 -> 1 -> 0

export const CAPTURE_CLIPS = {
  // Landing hero: slow orbit around the assembled instrument with a gentle internal reveal.
  hero: {
    frames: FPS * 8,
    at: (t) => ({ p: 0.5 * loop(t), yaw: 0.5 * loop(t) - 0.15 * Math.sin(2 * Math.PI * t), dolly: -0.3 + 0.08 * loop(t), x: 0.15, y: 0.3 }),
  },
  // Full eight-stage exploded sequence and reassembly.
  exploded: {
    frames: FPS * 6,
    at: (t) => ({ p: t, yaw: 0, dolly: -0.3, x: 0.2 }),
  },
  // Rings separate and settle again while the camera swings round.
  decomposition: {
    frames: FPS * 5,
    at: (t) => ({ p: 0.1 + 0.4 * loop(t), yaw: 0.55 * loop(t), dolly: -0.45 + 0.1 * loop(t), x: 0.2, y: 0.3 }),
  },
  // Push-in on the copper core.
  macro: {
    frames: FPS * 5,
    at: (t) => ({ p: 0.55, yaw: 0.12 * loop(t), dolly: 0.5 * loop(t) }),
  },
  // Side-on cutaway with the mechanism revealed.
  profile: {
    frames: FPS * 5,
    at: (t) => ({ p: 0.62 + 0.2 * loop(t), yaw: -1.11 + 0.18 * loop(t), dolly: -0.38, x: 0.25 }),
  },
};
