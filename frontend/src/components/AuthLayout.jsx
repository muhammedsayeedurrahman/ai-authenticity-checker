import React from 'react';
import { Link } from 'react-router-dom';
import ProofyxMonogram from './ProofyxMonogram';

/**
 * Shared layout for Login, Signup, and ForgotPassword pages.
 * Matte Obsidian + Warm Ivory + Burnished Copper architectural card.
 */
export default function AuthLayout({ title, children }) {
  return (
    <div className="min-h-screen flex items-center justify-center p-4 relative bg-bg-void text-text-1">
      {/* Restrained Burnished Copper ambient studio vignette */}
      <div
        className="fixed inset-0 pointer-events-none"
        aria-hidden="true"
        style={{
          background: `
            radial-gradient(ellipse 55% 50% at 50% 35%, rgba(216,154,123,0.10) 0%, transparent 70%),
            radial-gradient(ellipse 40% 45% at 75% 70%, rgba(143,117,75,0.06) 0%, transparent 65%)
          `,
        }}
      />

      <div className="w-full max-w-sm relative z-10 card p-8 sm:p-9 rounded-xl border border-border-mid shadow-modal">
        {/* Brand */}
        <div className="text-center mb-7 space-y-2">
          <Link to="/" className="inline-flex items-center justify-center gap-2 no-underline">
            <ProofyxMonogram size={28} />
            <span className="font-mono text-xs font-semibold text-text-1">
              PROOFYX
            </span>
          </Link>
          <h1 className="font-serif text-2xl font-normal tracking-tight text-text-1">{title}</h1>
        </div>

        {children}
      </div>
    </div>
  );
}
