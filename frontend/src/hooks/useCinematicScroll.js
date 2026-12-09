import { useLayoutEffect } from 'react';
import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';

/**
 * Scroll-scrubbed storytelling for the landing page (reversible, no pinning, no hijacking).
 *
 * Elements opt in through data attributes inside `rootRef`:
 *   data-cine="text"        copy block rises and fades in
 *   data-cine="frame"       video frame settles from slightly small/dim to full size
 *   data-cine="hero-media"  hero film drifts and grows slightly as the hero scrolls away
 *   data-cine="hero-copy"   hero copy eases out over the same distance
 *
 * Frames only ever scale and fade: nothing is clipped or masked, so footage stays whole.
 * Reduced motion: nothing is registered, content renders in its final state.
 * Mobile (<768px): text reveals only, no frame or hero transforms.
 */
export default function useCinematicScroll(rootRef) {
  useLayoutEffect(() => {
    const root = rootRef.current;
    if (!root || typeof window.matchMedia !== 'function') return undefined;

    gsap.registerPlugin(ScrollTrigger);
    const mm = gsap.matchMedia();

    const scrub = (el, from, to, start, end) =>
      gsap.fromTo(el, from, {
        ...to,
        ease: 'none',
        scrollTrigger: { trigger: el, start, end, scrub: 0.6, invalidateOnRefresh: true },
      });

    mm.add('(prefers-reduced-motion: no-preference)', () => {
      root.querySelectorAll('[data-cine="text"]').forEach((el) => {
        scrub(el, { opacity: 0, y: 28 }, { opacity: 1, y: 0 }, 'top 92%', 'top 62%');
      });
    });

    mm.add('(prefers-reduced-motion: no-preference) and (min-width: 768px)', () => {
      root.querySelectorAll('[data-cine="frame"]').forEach((el) => {
        scrub(el, { opacity: 0.4, scale: 0.94 }, { opacity: 1, scale: 1 }, 'top 95%', 'top 45%');
      });

      const hero = root.querySelector('[data-cine="hero-media"]');
      const heroCopy = root.querySelector('[data-cine="hero-copy"]');
      const heroTrigger = { trigger: hero?.closest('section'), start: 'top top', end: 'bottom top', scrub: 0.6 };
      if (hero) gsap.to(hero, { scale: 1.05, y: -36, ease: 'none', scrollTrigger: heroTrigger });
      if (heroCopy) gsap.to(heroCopy, { opacity: 0.25, y: -24, ease: 'none', scrollTrigger: heroTrigger });
    });

    // Late layout changes (fonts, posters) move trigger positions.
    const refresh = () => ScrollTrigger.refresh();
    window.addEventListener('load', refresh);
    document.fonts?.ready.then(refresh);

    return () => {
      window.removeEventListener('load', refresh);
      mm.revert();
    };
  }, [rootRef]);
}
