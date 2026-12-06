import React from 'react';

/**
 * Geometric architectural monogram for ProofyX — brushed champagne-gold
 * precision optical frame & evidence prism.
 */
export default function ProofyxMonogram({ size = 28, className = '' }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      <rect
        x="1.5"
        y="1.5"
        width="29"
        height="29"
        rx="4"
        fill="#101721"
        stroke="#C6A66A"
        strokeOpacity="0.65"
        strokeWidth="1.2"
      />
      {/* Outer optical precision diamond */}
      <path
        d="M16 5.5L26.5 16L16 26.5L5.5 16L16 5.5Z"
        stroke="#C6A66A"
        strokeWidth="1.35"
      />
      {/* Inner smoked-glass evidence plane */}
      <path
        d="M16 10.5L21.5 16L16 21.5L10.5 16L16 10.5Z"
        fill="#612B3A"
        fillOpacity="0.85"
        stroke="#F0EDE5"
        strokeOpacity="0.7"
        strokeWidth="1"
      />
      {/* Center datum point */}
      <circle cx="16" cy="16" r="1.5" fill="#F0EDE5" />
    </svg>
  );
}
