import { afterEach, describe, expect, it, vi } from 'vitest';
import { render } from '@testing-library/react';
import CinematicInstrumentVideo from '../components/CinematicInstrumentVideo';

const PROPS = { src: '/a_1920w.mp4', srcMobile: '/a_1280w.mp4', poster: '/a.jpg', alt: 'clip' };

// jsdom has no matchMedia; match only the phone query
function stubMatchMedia(phone) {
  vi.stubGlobal('matchMedia', (q) => ({
    matches: q.includes('max-width: 639px') ? phone : false,
    addEventListener: () => {},
    removeEventListener: () => {},
  }));
}

afterEach(() => vi.unstubAllGlobals());

describe('CinematicInstrumentVideo', () => {
  it('serves the 720p derivative on phones', () => {
    stubMatchMedia(true);
    const { container } = render(<CinematicInstrumentVideo {...PROPS} />);
    expect(container.querySelector('video').getAttribute('src')).toBe('/a_1280w.mp4');
  });

  it('serves the 1080p source on desktop', () => {
    stubMatchMedia(false);
    const { container } = render(<CinematicInstrumentVideo {...PROPS} />);
    expect(container.querySelector('video').getAttribute('src')).toBe('/a_1920w.mp4');
  });

  it('falls back to src on phones when no mobile derivative exists', () => {
    stubMatchMedia(true);
    const { container } = render(<CinematicInstrumentVideo {...PROPS} srcMobile={undefined} />);
    expect(container.querySelector('video').getAttribute('src')).toBe('/a_1920w.mp4');
  });

  it('does not loop when loop is false', () => {
    stubMatchMedia(false);
    const { container } = render(<CinematicInstrumentVideo {...PROPS} loop={false} />);
    expect(container.querySelector('video').loop).toBe(false);
  });
});
