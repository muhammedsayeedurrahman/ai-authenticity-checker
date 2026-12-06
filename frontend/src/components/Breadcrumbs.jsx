import React from 'react';
import { Link, useLocation } from 'react-router-dom';
import { ChevronRight } from 'lucide-react';

const ROUTE_META = {
  dashboard:  { group: 'Workspace',          label: 'Investigation Overview' },
  app:        { group: 'Workspace',          label: 'Investigation Overview' },
  image:      { group: 'Forensic Analysis',  label: 'Image Forensics' },
  video:      { group: 'Forensic Analysis',  label: 'Video Deepfake Scan' },
  audio:      { group: 'Forensic Analysis',  label: 'Audio Voice Analysis' },
  document:   { group: 'Forensic Analysis',  label: 'Document Screening' },
  multimodal: { group: 'Forensic Analysis',  label: 'Multimodal Fusion' },
  history:    { group: 'Investigations',     label: 'Case History' },
  complaint:  { group: 'Investigations',     label: 'Cyber Complaint' },
  legal:      { group: 'Legal Intelligence', label: 'Case Law & Legal References' },
  compliance: { group: 'Operations',         label: 'Compliance Console' },
  system:     { group: 'Operations',         label: 'System Status' },
};

export default function Breadcrumbs({ compact = false }) {
  const { pathname } = useLocation();
  const segment = pathname.replace(/^\//, '').split('/')[0] || 'dashboard';
  const meta = ROUTE_META[segment];

  if (!meta) return null;

  return (
    <nav
      aria-label="Breadcrumb"
      className={`inline-flex items-center gap-1.5 text-xs ${compact ? '' : 'mb-4'}`}
    >
      <Link
        to="/dashboard"
        className="text-text-3 hover:text-text-1 transition-colors font-medium"
      >
        {meta.group}
      </Link>
      <ChevronRight size={12} className="text-text-3" />
      <span className="text-text-1 font-semibold">{meta.label}</span>
    </nav>
  );
}
