import { afterEach, describe, expect, it, vi } from 'vitest';

const SLOTS = ['hero', 'opticalDecomposition', 'macroAperture', 'explodedSupporting', 'internalProfile'];
const ABRAR_SLOTS = SLOTS;

async function loadMedia(source) {
  vi.resetModules();
  if (source) vi.stubEnv('VITE_MEDIA_SOURCE', source);
  return import('../data/mediaLibrary.js');
}

afterEach(() => vi.unstubAllEnvs());

describe('mediaLibrary', () => {
  it('rendered set is first-party for every slot', async () => {
    const { PROOFYX_MEDIA } = await loadMedia('rendered');
    SLOTS.forEach((slot) => expect(PROOFYX_MEDIA[slot].provenanceStatus).toBe('FIRST_PARTY_RENDER'));
  });

  it('defaults to the abrar set for every slot', async () => {
    const { PROOFYX_MEDIA } = await loadMedia();
    ABRAR_SLOTS.forEach((slot) => {
      const clip = PROOFYX_MEDIA[slot];
      expect(clip.provenanceStatus).toBe('DERIVATIVE_OF_ABRAR_MP4');
      expect(clip.mp4).toMatch(/^\/media\/proofyx\/abrar\/abrar_seq\d\d_.*_1920w\.mp4$/);
      expect(clip.mp4Mobile).toBe(clip.mp4.replace('_1920w', '_1280w'));
      expect(clip.poster).toMatch(/_poster\.jpg$/);
      expect(clip.loop).toBe(true);
    });
  });

  it('only the navy cross-section clip (hero) gets the edge fade', async () => {
    const { PROOFYX_MEDIA } = await loadMedia();
    expect(PROOFYX_MEDIA.hero.edgeFade).toBe(true);
    ['opticalDecomposition', 'macroAperture', 'explodedSupporting', 'internalProfile'].forEach((slot) =>
      expect(PROOFYX_MEDIA[slot].edgeFade).toBeFalsy(),
    );
  });

  it('original set is still selectable', async () => {
    const { PROOFYX_MEDIA } = await loadMedia('original');
    expect(PROOFYX_MEDIA.hero.provenanceStatus).toBe('PROVENANCE_RESTRICTED_RETAINED_UNMODIFIED');
  });

  it('clipProps maps a media entry to CinematicInstrumentVideo props', async () => {
    const { PROOFYX_MEDIA, clipProps } = await loadMedia();
    const entry = PROOFYX_MEDIA.macroAperture;
    expect(clipProps(entry)).toEqual({
      src: entry.mp4,
      srcMobile: entry.mp4Mobile,
      poster: entry.poster,
      alt: entry.alt,
      loop: true,
      edgeFade: undefined,
    });
  });
});
