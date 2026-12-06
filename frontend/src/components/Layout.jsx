import React, { useEffect, useState } from 'react';
import { Outlet, useLocation, Link } from 'react-router-dom';
import { motion, AnimatePresence } from 'framer-motion';
import { Menu, Sun, Moon, Plus } from 'lucide-react';
import ErrorBoundary from './ErrorBoundary';
import Toaster from './Toaster';
import Sidebar from './Sidebar';
import Breadcrumbs from './Breadcrumbs';
import useForensicStore from '../store/useForensicStore';
import useThemeStore from '../store/useThemeStore';
import ProofyxMonogram from './ProofyxMonogram';

export default function Layout() {
  const { fetchStatus, systemStatus, isStatusLoading } = useForensicStore();
  const { theme, toggleTheme } = useThemeStore();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const location = useLocation();

  useEffect(() => {
    fetchStatus();
  }, [fetchStatus]);

  useEffect(() => {
    setMobileMenuOpen(false);
  }, [location.pathname]);

  const hasStatus = Array.isArray(systemStatus?.loaded_models);
  const loadedCount = hasStatus ? systemStatus.loaded_models.length : null;

  const pipelineLabel = isStatusLoading
    ? 'Checking engines…'
    : loadedCount === null
      ? 'Pipeline status unavailable'
      : loadedCount > 0
        ? `Engines Online · ${loadedCount} active`
        : 'Engines Offline';

  const pipelineDot = isStatusLoading
    ? 'bg-risk-caution'
    : loadedCount && loadedCount > 0
      ? 'bg-risk-clear'
      : 'bg-risk-critical';

  return (
    <div className="min-h-screen flex flex-col relative overflow-x-hidden bg-bg-void text-text-1">
      <Sidebar open={mobileMenuOpen} onClose={() => setMobileMenuOpen(false)} />

      {/* Mobile-only top bar */}
      <header className="md:hidden sticky top-0 z-40 flex items-center justify-between px-4 h-14 bg-bg-card/95 backdrop-blur-md border-b border-border-dim">
        <Link to="/" className="flex items-center gap-2" title="ProofyX Home">
          <ProofyxMonogram size={26} />
          <span className="font-mono font-semibold text-sm tracking-[0.12em] uppercase text-text-1">
            PROOFYX
          </span>
        </Link>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={toggleTheme}
            className="p-2 rounded-full border border-border-dim bg-bg-elevated text-text-2 hover:text-text-1 transition-colors"
            aria-label={theme === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
            title={theme === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
          >
            {theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />}
          </button>
          <button
            type="button"
            onClick={() => setMobileMenuOpen((prev) => !prev)}
            className="p-2 rounded border border-border-dim bg-bg-elevated text-text-1 transition-colors"
            aria-label="Toggle navigation"
          >
            <Menu size={18} />
          </button>
        </div>
      </header>

      {/* Desktop sticky top utility bar */}
      <header className="hidden md:flex sticky top-0 z-30 md:pl-[72px] h-14 items-center bg-bg-card/90 backdrop-blur-md border-b border-border-dim">
        <div className="w-full max-w-7xl mx-auto px-8 flex items-center justify-between gap-4">
          <Breadcrumbs compact />

          <div className="flex items-center gap-2.5">
            <Link
              to="/system"
              className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full text-[11.5px] font-medium bg-bg-inset hover:bg-bg-elevated border border-border-dim hover:border-border-mid text-text-2 hover:text-text-1 transition-colors"
              title="View forensic engine status"
            >
              <span className={`w-1.5 h-1.5 rounded-full ${pipelineDot}`} />
              <span>{pipelineLabel}</span>
            </Link>

            <button
              type="button"
              onClick={toggleTheme}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-[11.5px] font-medium bg-bg-elevated hover:bg-bg-inset border border-border-dim hover:border-border-mid text-text-2 hover:text-text-1 transition-colors"
              aria-label={theme === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
              title={theme === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
            >
              {theme === 'dark' ? <Sun size={13} /> : <Moon size={13} />}
              <span className="hidden lg:inline">{theme === 'dark' ? 'Light' : 'Dark'}</span>
            </button>

            {location.pathname !== '/image' && (
              <Link
                to="/image"
                className="btn-primary !rounded-full !py-1.5 !px-3.5 !text-xs"
              >
                <Plus size={14} />
                <span>New Analysis</span>
              </Link>
            )}
          </div>
        </div>
      </header>

      {/* Main Page Area with subtle 3D depth entry */}
      <main className="flex-1 w-full md:pl-[72px] px-4 sm:px-8 py-6 relative z-10 spatial-stage">
        <div className="max-w-7xl mx-auto">
          <ErrorBoundary>
            <AnimatePresence mode="wait">
              <motion.div
                key={location.pathname}
                initial={{ opacity: 0, y: 12, scale: 0.992 }}
                animate={{ opacity: 1, y: 0, scale: 1 }}
                exit={{ opacity: 0, y: -8, scale: 0.995 }}
                transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
              >
                <Outlet />
              </motion.div>
            </AnimatePresence>
          </ErrorBoundary>
        </div>
      </main>

      {/* Archival Forensic Footer */}
      <footer className="md:pl-[72px] py-4 px-4 sm:px-8 text-xs text-text-3 border-t border-border-dim bg-bg-card/90 backdrop-blur-md relative z-10">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-text-1 tracking-wide uppercase font-mono text-[11px]">ProofyX</span>
            <span>·</span>
            <span>Forensic Intelligence Platform</span>
          </div>
          <Link
            to="/system"
            className="font-mono text-[11px] text-text-2 hover:text-text-1 transition-colors inline-flex items-center gap-1.5"
          >
            <span className={`w-1.5 h-1.5 rounded-full ${pipelineDot}`} />
            {pipelineLabel}
          </Link>
        </div>
      </footer>

      <Toaster />
    </div>
  );
}
