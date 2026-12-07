import React, { useEffect, useState } from 'react';
import { NavLink, Link } from 'react-router-dom';
import { motion, AnimatePresence } from 'framer-motion';
import {
  Image,
  Film,
  Mic,
  FileSearch,
  Layers,
  LayoutDashboard,
  Clock,
  Activity,
  ShieldAlert,
  ShieldCheck,
  Scale,
  LogOut,
  Bot,
} from 'lucide-react';
import useForensicStore from '../store/useForensicStore';
import useAuthStore from '../store/useAuthStore';
import { isAuthEnabled } from '../services/supabase';
import ProofyxMonogram from './ProofyxMonogram';

const NAV_GROUPS = [
  {
    id: 'workspace',
    label: 'Workspace',
    items: [
      { to: '/dashboard', icon: LayoutDashboard, label: 'Dashboard', exact: true },
    ],
  },
  {
    id: 'analysis',
    label: 'Forensic Analysis',
    items: [
      { to: '/image',      icon: Image,      label: 'Image' },
      { to: '/video',      icon: Film,       label: 'Video' },
      { to: '/audio',      icon: Mic,        label: 'Audio' },
      { to: '/document',   icon: FileSearch, label: 'Document' },
      { to: '/multimodal', icon: Layers,     label: 'Multimodal' },
    ],
  },
  {
    id: 'investigations',
    label: 'Investigations',
    items: [
      { to: '/history',   icon: Clock,       label: 'History' },
      { to: '/complaint', icon: ShieldAlert, label: 'Cyber Complaint' },
    ],
  },
  {
    id: 'legal',
    label: 'Legal Intelligence',
    items: [
      { to: '/legal', icon: Scale, label: 'Legal Intelligence' },
    ],
  },
  {
    id: 'operations',
    label: 'Operations',
    items: [
      { to: '/compliance', icon: ShieldCheck, label: 'Compliance' },
      { to: '/system',     icon: Activity,    label: 'System Status' },
      { to: 'https://huggingface.co/spaces/abr-6024/proofyx-hr-bot', icon: Bot, label: 'HR bot', external: true },
    ],
  },
];

const COLLAPSED_WIDTH = 72;
const EXPANDED_WIDTH = 232;

function SidebarLabel({ showLabel, children }) {
  return (
    <motion.span
      animate={{ opacity: showLabel ? 1 : 0, width: showLabel ? 'auto' : 0 }}
      transition={{ duration: 0.16 }}
      className="whitespace-nowrap overflow-hidden"
    >
      {children}
    </motion.span>
  );
}

function SidebarLink({ to, exact, external, icon: Icon, label, onClick, showLabel }) {
  if (external) {
    return (
      <a
        href={to}
        target="_blank"
        rel="noopener noreferrer"
        title={label}
        className={`nav-item w-full group ${showLabel ? '' : 'justify-center gap-0 px-0'}`}
        onClick={onClick}
      >
        <Icon
          size={17}
          className="flex-shrink-0 transition-transform duration-200 group-hover:scale-110 group-hover:-translate-y-0.5"
        />
        <SidebarLabel showLabel={showLabel}>{label}</SidebarLabel>
      </a>
    );
  }

  return (
    <NavLink
      to={to}
      end={exact}
      title={label}
      className={({ isActive }) =>
        `nav-item w-full group ${isActive ? 'active' : ''} ${
          showLabel ? 'px-3' : 'justify-center gap-0 px-0 w-10 h-10 mx-auto'
        }`
      }
      onClick={onClick}
    >
      {({ isActive }) => (
        <>
          {isActive && showLabel && (
            <motion.span
              layoutId="sidebar-active"
              className="absolute left-0 top-1.5 bottom-1.5 w-[3px] rounded-r-full bg-accent"
              transition={{ type: 'spring', stiffness: 420, damping: 34 }}
            />
          )}
          <Icon
            size={16}
            className="flex-shrink-0 transition-colors"
          />
          <SidebarLabel showLabel={showLabel}>{label}</SidebarLabel>
        </>
      )}
    </NavLink>
  );
}

export default function Sidebar({ open = true, onClose = () => {} }) {
  const { systemStatus, isStatusLoading } = useForensicStore();
  const { user, signOut } = useAuthStore();
  const hasStatus = Array.isArray(systemStatus?.loaded_models);
  const loadedCount = hasStatus ? systemStatus.loaded_models.length : null;

  const hasMatchMedia = typeof window !== 'undefined' && typeof window.matchMedia === 'function';
  const [isDesktop, setIsDesktop] = useState(
    () => hasMatchMedia && window.matchMedia('(min-width: 768px)').matches,
  );

  useEffect(() => {
    if (!hasMatchMedia) return;
    const mql = window.matchMedia('(min-width: 768px)');
    const handler = (e) => setIsDesktop(e.matches);
    mql.addEventListener('change', handler);
    return () => mql.removeEventListener('change', handler);
  }, [hasMatchMedia]);

  const [isExpanded, setIsExpanded] = useState(false);
  const handleBlurCapture = (e) => {
    if (!e.currentTarget.contains(e.relatedTarget)) setIsExpanded(false);
  };

  const visible = isDesktop || open;
  const showLabel = !isDesktop || isExpanded;
  const width = !isDesktop ? EXPANDED_WIDTH : (isExpanded ? EXPANDED_WIDTH : COLLAPSED_WIDTH);

  const statusText = isStatusLoading
    ? 'Checking pipeline…'
    : loadedCount === null
      ? 'Status unknown'
      : loadedCount > 0
        ? `${loadedCount} model${loadedCount !== 1 ? 's' : ''} active`
        : 'Pipeline unavailable';

  const statusDotClass = isStatusLoading
    ? 'bg-risk-caution'
    : loadedCount && loadedCount > 0
      ? 'bg-risk-clear'
      : 'bg-risk-critical';

  return (
    <>
      <AnimatePresence>
        {open && !isDesktop && (
          <motion.div
            className="md:hidden fixed inset-0 z-[45] bg-slate-950/50 backdrop-blur-xs"
            onClick={onClose}
            aria-hidden="true"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.18 }}
          />
        )}
      </AnimatePresence>

      <motion.aside
        className="flex flex-col h-screen fixed left-0 top-0 z-50 bg-bg-card border-r border-border-dim overflow-hidden"
        animate={{ x: visible ? 0 : '-100%', width }}
        transition={{ type: 'spring', stiffness: 360, damping: 36 }}
        onMouseEnter={() => isDesktop && setIsExpanded(true)}
        onMouseLeave={() => isDesktop && setIsExpanded(false)}
        onFocusCapture={() => isDesktop && setIsExpanded(true)}
        onBlurCapture={handleBlurCapture}
      >
        {/* Brand */}
        <Link
          to="/"
          className={`h-14 flex items-center border-b border-border-dim flex-shrink-0 ${
            showLabel ? 'px-4 gap-2.5' : 'justify-center px-0'
          }`}
          title="ProofyX Home"
        >
          <ProofyxMonogram size={28} className="flex-shrink-0" />
          <SidebarLabel showLabel={showLabel}>
            <div className="flex flex-col leading-none">
              <span className="text-[13px] font-mono font-semibold tracking-[0.12em] uppercase text-text-1">
                PROOFYX
              </span>
              <span className="text-[9.5px] font-mono text-accent mt-0.5 tracking-wider">
                FORENSIC LAB
              </span>
            </div>
          </SidebarLabel>
        </Link>

        {/* Grouped Navigation */}
        <nav className="flex-1 px-2.5 py-3 space-y-3 overflow-y-auto no-scrollbar" aria-label="Main navigation">
          {NAV_GROUPS.map((group, idx) => (
            <div key={group.id} className="space-y-0.5">
              {showLabel ? (
                <p className="px-3 pt-1 pb-1 text-[10px] font-semibold uppercase tracking-[0.08em] text-text-3 select-none">
                  {group.label}
                </p>
              ) : (
                idx > 0 && <div className="mx-3 my-2 h-px bg-border-dim" />
              )}
              {group.items.map((link) => (
                <SidebarLink key={link.to} {...link} onClick={onClose} showLabel={showLabel} />
              ))}
            </div>
          ))}
        </nav>

        {/* Bottom Status & User */}
        <div className="px-2.5 py-3 space-y-1.5 border-t border-border-dim bg-bg-inset/50">
          {isAuthEnabled() && user && (
            <div className="flex items-center justify-between px-2.5 py-1.5 rounded-md bg-bg-card border border-border-dim">
              <SidebarLabel showLabel={showLabel}>
                <p className="text-[12px] font-medium truncate min-w-0 text-text-2">
                  {user.email}
                </p>
              </SidebarLabel>
              <button
                onClick={signOut}
                title="Sign out"
                aria-label="Sign out"
                className="p-1 rounded transition-colors ml-1.5 flex-shrink-0 hover:bg-bg-inset text-text-3 hover:text-text-1"
              >
                <LogOut size={13} />
              </button>
            </div>
          )}

          <Link
            to="/system"
            onClick={onClose}
            className={`flex items-center rounded-md py-1.5 transition-colors hover:bg-bg-inset ${
              showLabel ? 'gap-2.5 px-2.5' : 'justify-center px-0'
            }`}
            title={statusText}
          >
            <span className={`w-2 h-2 rounded-full flex-shrink-0 ${statusDotClass}`} />
            <SidebarLabel showLabel={showLabel}>
              <span className="text-[11.5px] font-mono text-text-2">
                {statusText}
              </span>
            </SidebarLabel>
          </Link>
        </div>
      </motion.aside>
    </>
  );
}
