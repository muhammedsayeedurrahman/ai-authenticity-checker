import React from 'react';

/**
 * Editorial forensic page header — Instrument Serif display title,
 * restrained Manrope subtitle, and Burnished Copper icon housing.
 */
export default function PageHeader({ icon: Icon, title, subtitle, badge, actions }) {
  return (
    <header className="flex items-start justify-between flex-wrap gap-4 mb-6 pb-5 border-b border-border-dim">
      <div className="flex items-start gap-3.5">
        {Icon && (
          <div className="w-10 h-10 rounded-lg flex-shrink-0 flex items-center justify-center bg-bg-inset border border-border-mid text-accent mt-0.5">
            <Icon size={18} />
          </div>
        )}
        <div className="space-y-1">
          <div className="flex items-center gap-2.5 flex-wrap">
            <h1 className="font-sans text-2xl sm:text-[28px] font-bold tracking-[-0.025em] text-text-1 leading-[1.1]">
              {title}
            </h1>
            {badge && (
              <span className="text-[11px] font-mono font-medium px-2.5 py-0.5 rounded-full bg-bg-inset text-text-2 border border-border-dim">
                {badge}
              </span>
            )}
          </div>
          {subtitle && (
            <p className="text-xs sm:text-sm text-text-2 leading-relaxed max-w-2xl">
              {subtitle}
            </p>
          )}
        </div>
      </div>
      {actions && <div className="flex items-center gap-2 self-center">{actions}</div>}
    </header>
  );
}
