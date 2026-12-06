import React from 'react';

/**
 * Clean, restrained forensic page header with structured hierarchy.
 */
export default function PageHeader({ icon: Icon, title, subtitle, badge, actions }) {
  return (
    <header className="flex items-start justify-between flex-wrap gap-4 mb-6 pb-4 border-b border-border-dim">
      <div className="flex items-start gap-3">
        {Icon && (
          <div className="w-9 h-9 rounded-lg flex-shrink-0 flex items-center justify-center bg-bg-inset border border-border-dim text-accent mt-0.5">
            <Icon size={18} />
          </div>
        )}
        <div className="space-y-0.5">
          <div className="flex items-center gap-2.5 flex-wrap">
            <h1 className="text-xl sm:text-2xl font-semibold tracking-tight text-text-1 leading-tight">
              {title}
            </h1>
            {badge && (
              <span className="text-[11px] font-mono font-medium px-2 py-0.5 rounded bg-bg-inset text-text-2 border border-border-dim">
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
