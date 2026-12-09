/**
 * Central media asset registry for ProofyX original uploaded optical instrument films.
 *
 * Provenance & Brand Audit Record (all 5 active videos retained byte-for-byte unmodified;
 * mandatory Google/Gemini 72x72px provenance watermark at (1704,864) is NOT altered,
 * cropped, or obscured — flagged for authorized clean export replacement when available):
 *   - Video 01 (d870ae24): Optical decomposition / ring separation  [RETAINED — NEEDS CLEAN EXPORT]
 *   - Video 02 (77a4ebca): Macro aperture inspection push-in        [RETAINED — NEEDS CLEAN EXPORT]
 *   - Video 03 (225b6ba9): Exploded-view workflow supporting visual [RETAINED — NEEDS CLEAN EXPORT]
 *   - Video 04 (863faa20): Square chassis + embedded ProofyX text   [REJECTED — EXCLUDED]
 *   - Video 05 (2571bd8c): Landing hero cylindrical instrument film [RETAINED — NEEDS CLEAN EXPORT]
 *   - Video 06 (dcb250f0): Side-profile internal optical section    [RETAINED — NEEDS CLEAN EXPORT]
 */

const ORIGINAL_MEDIA = {
  // Video 05 — Landing Hero Candidate (cylindrical optical instrument)
  hero: {
    id: 'video-05-2571bd8c',
    mp4: '/media/proofyx/optical/Optical_instrument_product_film_2571bd8c_1080p.mp4',
    poster: '/media/proofyx/posters/hero-instrument-2571bd8c.jpg',
    provenanceStatus: 'PROVENANCE_RESTRICTED_RETAINED_UNMODIFIED',
    alt: 'ProofyX cylindrical optical forensic instrument — matte obsidian housing with rose-copper internal rings',
  },

  // Video 01 — Optical Decomposition (ring separation & reassembly)
  opticalDecomposition: {
    id: 'video-01-d870ae24',
    mp4: '/media/proofyx/optical/Mechanical_reassembly_sequence_optical_d870ae24_1080p.mp4',
    poster: '/media/proofyx/posters/optical-decomposition-d870ae24.jpg',
    provenanceStatus: 'PROVENANCE_RESTRICTED_RETAINED_UNMODIFIED',
    alt: 'ProofyX optical decomposition — exploded copper-edged optical rings separating and reassembling',
  },

  // Video 02 — Macro Aperture Inspection (camera approaching central aperture)
  macroAperture: {
    id: 'video-02-77a4ebca',
    mp4: '/media/proofyx/optical/Camera_approaches_optical_instrument_77a4ebca_1080p.mp4',
    poster: '/media/proofyx/posters/macro-aperture-77a4ebca.jpg',
    provenanceStatus: 'PROVENANCE_RESTRICTED_RETAINED_UNMODIFIED',
    alt: 'ProofyX macro aperture inspection — precision push-in toward the central optical aperture',
  },

  // Video 03 — Exploded-View Workflow Supporting Visual
  explodedSupporting: {
    id: 'video-03-225b6ba9',
    mp4: '/media/proofyx/optical/Optical_instrument_explosion_animation_225b6ba9_1080p.mp4',
    poster: '/media/proofyx/posters/exploded-supporting-225b6ba9.jpg',
    provenanceStatus: 'PROVENANCE_RESTRICTED_RETAINED_UNMODIFIED',
    alt: 'ProofyX exploded optical assembly — supporting cinematic reference showing separated optical elements',
  },

  // Video 06 — Internal Optical Inspection (side-profile optical cross-section)
  internalProfile: {
    id: 'video-06-dcb250f0',
    mp4: '/media/proofyx/optical/Optical_instrument_product_film_profile_dcb250f0_1080p.mp4',
    poster: '/media/proofyx/posters/internal-profile-dcb250f0.jpg',
    provenanceStatus: 'PROVENANCE_RESTRICTED_RETAINED_UNMODIFIED',
    alt: 'ProofyX internal optical inspection — side-profile cutaway exposing stacked internal lens elements',
  },
};

// Films rendered from the Three.js instrument by scripts/render_media.mjs (no third-party footage or marks).
const rendered = (name, alt) => ({
  id: `rendered-${name}`,
  mp4: `/media/proofyx/rendered/${name}.mp4`,
  poster: `/media/proofyx/rendered/posters/${name}.jpg`,
  provenanceStatus: 'FIRST_PARTY_RENDER',
  alt,
});

const RENDERED_MEDIA = {
  hero: rendered('hero', 'ProofyX optical forensic instrument in slow orbit, rose-copper rings and glass elements'),
  opticalDecomposition: rendered('decomposition', 'ProofyX optical rings separating and settling along the shared axis'),
  macroAperture: rendered('macro', 'ProofyX macro push-in on the rose-copper optical core'),
  explodedSupporting: rendered('exploded', 'ProofyX instrument exploding into its optical assemblies and reassembling'),
  internalProfile: rendered('profile', 'ProofyX side-profile cutaway exposing the stacked optical elements'),
};

// Trimmed, audio-free derivatives of the untouched abrar.mp4 (built by scripts/build_abrar_clips.sh).
// Seq 04 (grey box with generated text) is deliberately not used and seq 05 is trimmed before its part flips at 21 s;
// see docs/media/abrar-video-integration-brief.md. The hero uses seq 06 (owner's call, overriding the brief).
const abrar = (file, alt, extra = {}) => ({
  id: `abrar-${file}`,
  mp4: `/media/proofyx/abrar/${file}_1920w.mp4`,
  mp4Mobile: `/media/proofyx/abrar/${file}_1280w.mp4`,
  poster: `/media/proofyx/abrar/${file}_poster.jpg`,
  provenanceStatus: 'DERIVATIVE_OF_ABRAR_MP4',
  loop: true,
  alt,
  ...extra,
});

const ABRAR_MEDIA = {
  ...RENDERED_MEDIA,
  hero: abrar(
    'abrar_seq06_section_2370-2760',
    'Horizontal optical cross-section: graphite capsule frame around a stack of copper-rimmed glass elements (optical construction reference footage)',
    { edgeFade: true },
  ),
  opticalDecomposition: abrar(
    'abrar_seq01_rings_0000-0240',
    'Copper-edged optical rings separating along a shared axis (optical construction reference footage)',
  ),
  macroAperture: abrar(
    'abrar_seq02_macro_0400-0780',
    'Macro push-in on a circular optical aperture with copper and graphite rings (optical construction reference footage)',
  ),
  explodedSupporting: abrar(
    'abrar_seq03_lens_0790-1175',
    'Lens assembly separating into glass elements, collars and a copper core (optical construction reference footage)',
  ),
  internalProfile: abrar(
    'abrar_seq05_cutaway_1580-2000',
    'Transparent circular cutaway with copper internals in slow orbit (optical construction reference footage)',
  ),
};

const MEDIA_SETS = { original: ORIGINAL_MEDIA, rendered: RENDERED_MEDIA, abrar: ABRAR_MEDIA };

/**
 * Active film set. Default is the abrar.mp4 derivatives (authorised export).
 * VITE_MEDIA_SOURCE=rendered uses the all-first-party renders; =original the original uploaded films
 * (no code change; source footage is untouched).
 */
export const PROOFYX_MEDIA = MEDIA_SETS[import.meta.env.VITE_MEDIA_SOURCE] ?? ABRAR_MEDIA;

/** Maps a media entry to CinematicInstrumentVideo props. */
export const clipProps = (m) => ({
  src: m.mp4,
  srcMobile: m.mp4Mobile,
  poster: m.poster,
  alt: m.alt,
  loop: m.loop,
  edgeFade: m.edgeFade,
});
