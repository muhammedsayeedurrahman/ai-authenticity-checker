/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        // Dark Royal Obsidian (default) & Warm Ivory Light Mode tokens (index.css)
        bg: {
          void:     'var(--bg-void)',
          base:     'var(--bg-base)',
          card:     'var(--bg-card)',
          elevated: 'var(--bg-elevated)',
          inset:    'var(--bg-inset)',
        },
        border: {
          dim:  'var(--border-dim)',
          mid:  'var(--border-mid)',
          glow: 'var(--border-glow)',
        },
        accent: {
          DEFAULT: 'var(--accent)',
          dim:     'var(--accent-dim)',
          glow:    'var(--accent-glow)',
          2:       'var(--accent-2)',
        },
        text: {
          1: 'var(--text-1)',
          2: 'var(--text-2)',
          3: 'var(--text-3)',
        },
        risk: {
          clear:       'var(--risk-clear)',
          caution:     'var(--risk-caution)',
          critical:    'var(--risk-critical)',
          clearDim:    'var(--risk-clear-dim)',
          cautionDim:  'var(--risk-caution-dim)',
          criticalDim: 'var(--risk-critical-dim)',
        },
      },
      boxShadow: {
        'card':       'var(--shadow-card)',
        'card-hover': 'var(--shadow-card-hover)',
        'modal':      'var(--shadow-modal)',
        'glow-blue':  '0 0 0 3px var(--accent-dim)',
        'glow-cyan':  '0 0 0 3px var(--accent-dim)',
        'glow-green': '0 0 0 3px var(--risk-clear-dim)',
        'glow-red':   '0 0 0 3px var(--risk-critical-dim)',
        'glow-amber': '0 0 0 3px var(--risk-caution-dim)',
      },
      fontFamily: {
        sans:    ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        serif:   ['"Instrument Serif"', 'Georgia', 'serif'],
        mono:    ['"IBM Plex Mono"', 'ui-monospace', 'SFMono-Regular', 'monospace'],
        display: ['"Instrument Serif"', 'Georgia', 'serif'],
      },
      borderRadius: {
        DEFAULT: '6px',
      },
      animation: {
        'fade-in':  'fadeIn 0.25s ease-out',
        'slide-up': 'slideUp 0.3s cubic-bezier(0.22, 1, 0.36, 1)',
        'shimmer':  'shimmer 1.6s linear infinite',
      },
      keyframes: {
        fadeIn:  { '0%': { opacity: 0 }, '100%': { opacity: 1 } },
        slideUp: { '0%': { opacity: 0, transform: 'translateY(8px)' }, '100%': { opacity: 1, transform: 'translateY(0)' } },
        shimmer: { '0%': { backgroundPosition: '-200% 0' }, '100%': { backgroundPosition: '200% 0' } },
      },
    },
  },
  plugins: [],
};
