import React, { useMemo, useState } from 'react';
import { motion } from 'framer-motion';
import {
  Scale,
  Search,
  ExternalLink,
  Globe,
  Landmark,
  FileText,
  AlertCircle,
  BookOpen,
  ShieldAlert,
} from 'lucide-react';
import { Link } from 'react-router-dom';
import PageHeader from '../components/PageHeader';
import { fadeUp } from '../utils/animations';
import {
  LEGAL_INTELLIGENCE_RECORDS,
  UNODC_LINKS,
} from '../data/legalIntelligence';

const JURISDICTIONS = ['All', 'India', 'International'];
const CRIME_TYPES = ['All', 'Cybercrime', 'Fraud & Impersonation', 'Electronic Evidence'];
const SOURCES = ['All', 'UNODC SHERLOC', 'India Code', 'Supreme Court of India', 'MeitY / Gazette of India'];

export default function LegalIntelligence() {
  const [query, setQuery] = useState('');
  const [jurisdiction, setJurisdiction] = useState('All');
  const [crimeType, setCrimeType] = useState('All');
  const [sourceFilter, setSourceFilter] = useState('All');

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return LEGAL_INTELLIGENCE_RECORDS.filter((rec) => {
      if (jurisdiction !== 'All' && rec.jurisdiction !== jurisdiction) return false;
      if (crimeType !== 'All' && rec.crimeType !== crimeType) return false;
      if (sourceFilter !== 'All' && rec.source !== sourceFilter) return false;
      if (!q) return true;
      return (
        rec.title.toLowerCase().includes(q) ||
        rec.citation.toLowerCase().includes(q) ||
        rec.summary.toLowerCase().includes(q) ||
        rec.evidencePrinciples.toLowerCase().includes(q) ||
        rec.crossCutting.toLowerCase().includes(q)
      );
    });
  }, [query, jurisdiction, crimeType, sourceFilter]);

  return (
    <motion.div initial="hidden" animate="visible" variants={fadeUp} className="space-y-6 pb-10">
      <PageHeader
        icon={Scale}
        title="Legal Intelligence"
        subtitle="Research electronic-evidence jurisprudence, Indian statutory provisions, and international UNODC SHERLOC comparative resources."
        badge="Source-Grounded"
        actions={
          <Link to="/complaint" className="btn-ghost text-xs">
            <ShieldAlert size={14} />
            Cyber Complaint Workbench
          </Link>
        }
      />

      {/* Methodological Notice — strict separation of international vs Indian binding law */}
      <div className="card p-4 bg-bg-inset/70 border-border-mid flex items-start gap-3">
        <AlertCircle size={16} className="text-accent flex-shrink-0 mt-0.5" />
        <div className="text-xs text-text-2 leading-relaxed space-y-1">
          <p className="font-semibold text-text-1">
            Distinction between Indian Primary Law and UNODC International Material
          </p>
          <p>
            <strong>UNODC SHERLOC</strong> case-law and legislation summaries are <em>comparative international resources</em> — they are not automatically binding Indian court precedents. Statutory references and Indian Supreme Court decisions below are kept strictly distinct and link to official sources for verification by a qualified legal professional.
          </p>
        </div>
      </div>

      {/* Search & Filter Panel */}
      <div className="card space-y-4">
        <div className="relative">
          <Search size={15} className="absolute left-3.5 top-1/2 -translate-y-1/2 text-text-3 pointer-events-none" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search legal topics — e.g. electronic evidence, Section 63, deepfake impersonation, fraud, UNODC…"
            className="field-input pl-10"
            aria-label="Search legal intelligence"
          />
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          <div>
            <label className="label-tag block mb-1.5">Jurisdiction</label>
            <select
              value={jurisdiction}
              onChange={(e) => setJurisdiction(e.target.value)}
              className="field-input text-xs"
            >
              {JURISDICTIONS.map((opt) => (
                <option key={opt} value={opt}>{opt}</option>
              ))}
            </select>
          </div>
          <div>
            <label className="label-tag block mb-1.5">Category / Crime Type</label>
            <select
              value={crimeType}
              onChange={(e) => setCrimeType(e.target.value)}
              className="field-input text-xs"
            >
              {CRIME_TYPES.map((opt) => (
                <option key={opt} value={opt}>{opt}</option>
              ))}
            </select>
          </div>
          <div>
            <label className="label-tag block mb-1.5">Source Authority</label>
            <select
              value={sourceFilter}
              onChange={(e) => setSourceFilter(e.target.value)}
              className="field-input text-xs"
            >
              {SOURCES.map((opt) => (
                <option key={opt} value={opt}>{opt}</option>
              ))}
            </select>
          </div>
        </div>

        {/* Official UNODC SHERLOC Portal Quick Links */}
        <div className="pt-3 border-t border-border-dim flex flex-wrap items-center justify-between gap-3">
          <span className="text-xs text-text-2 inline-flex items-center gap-1.5">
            <Globe size={13} className="text-accent" />
            Official UNODC SHERLOC Portals (external):
          </span>
          <div className="flex flex-wrap gap-2">
            <a
              href={UNODC_LINKS.caseLaw}
              target="_blank"
              rel="noopener noreferrer"
              className="btn-ghost !py-1 !px-2.5 text-xs"
            >
              UNODC Case Law DB
              <ExternalLink size={12} />
            </a>
            <a
              href={UNODC_LINKS.legislation}
              target="_blank"
              rel="noopener noreferrer"
              className="btn-ghost !py-1 !px-2.5 text-xs"
            >
              UNODC Legislation DB
              <ExternalLink size={12} />
            </a>
            <a
              href={UNODC_LINKS.scope}
              target="_blank"
              rel="noopener noreferrer"
              className="btn-ghost !py-1 !px-2.5 text-xs"
            >
              Cross-Cutting Scope
              <ExternalLink size={12} />
            </a>
          </div>
        </div>
      </div>

      {/* Results Count */}
      <div className="flex items-center justify-between text-xs text-text-3 px-0.5">
        <span className="font-mono">
          Showing {filtered.length} of {LEGAL_INTELLIGENCE_RECORDS.length} source-grounded reference{LEGAL_INTELLIGENCE_RECORDS.length !== 1 ? 's' : ''}
        </span>
        {(query || jurisdiction !== 'All' || crimeType !== 'All' || sourceFilter !== 'All') && (
          <button
            type="button"
            onClick={() => {
              setQuery('');
              setJurisdiction('All');
              setCrimeType('All');
              setSourceFilter('All');
            }}
            className="text-accent hover:underline font-medium"
          >
            Reset filters
          </button>
        )}
      </div>

      {/* Structured Legal Intelligence Cards */}
      {filtered.length === 0 ? (
        <div className="card text-center py-10 space-y-2">
          <BookOpen size={22} className="mx-auto text-text-3" />
          <p className="text-sm font-medium text-text-1">No matching references in local index</p>
          <p className="text-xs text-text-2 max-w-md mx-auto">
            Query the official UNODC SHERLOC Case Law Database directly for broader international jurisprudence.
          </p>
          <div className="pt-2">
            <a
              href={UNODC_LINKS.caseLaw}
              target="_blank"
              rel="noopener noreferrer"
              className="btn-primary text-xs"
            >
              Open UNODC SHERLOC Portal
              <ExternalLink size={13} />
            </a>
          </div>
        </div>
      ) : (
        <div className="space-y-4">
          {filtered.map((rec) => {
            const isInternational = rec.jurisdiction === 'International';
            return (
              <article key={rec.id} className="card space-y-3.5">
                {/* Header row */}
                <div className="flex items-start justify-between flex-wrap gap-3">
                  <div className="space-y-1">
                    <div className="flex items-center gap-2 flex-wrap">
                      <span
                        className={`inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-mono font-medium border ${
                          isInternational
                            ? 'bg-bg-inset text-text-2 border-border-mid'
                            : 'bg-accent-dim text-accent border-accent/25'
                        }`}
                      >
                        {isInternational ? <Globe size={11} /> : <Landmark size={11} />}
                        {rec.authorityType}
                      </span>
                      <span className="text-[11px] font-mono text-text-3">
                        {rec.jurisdiction} · {rec.courtOrBody} · {rec.date}
                      </span>
                    </div>
                    <h2 className="text-base font-semibold text-text-1 leading-snug">
                      {rec.title}
                    </h2>
                    <p className="text-xs font-mono text-text-3">{rec.citation}</p>
                  </div>

                  <a
                    href={rec.sourceUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="btn-ghost !py-1.5 !px-3 text-xs flex-shrink-0"
                  >
                    Open Official Source
                    <ExternalLink size={12} />
                  </a>
                </div>

                {/* Structured Summary Grid */}
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-3 pt-2 border-t border-border-dim">
                  <div className="inset-panel p-3 space-y-1">
                    <p className="label-tag flex items-center gap-1.5">
                      <FileText size={11} />
                      Source Summary
                    </p>
                    <p className="text-xs text-text-2 leading-relaxed">{rec.summary}</p>
                  </div>

                  <div className="inset-panel p-3 space-y-1">
                    <p className="label-tag">Evidence Principles</p>
                    <p className="text-xs text-text-2 leading-relaxed">{rec.evidencePrinciples}</p>
                  </div>

                  <div className="inset-panel p-3 space-y-1">
                    <p className="label-tag">Investigation Relevance &amp; Caveats</p>
                    <p className="text-xs text-text-2 leading-relaxed">{rec.relevance}</p>
                  </div>
                </div>

                {/* Footer metadata */}
                <div className="flex items-center justify-between flex-wrap gap-2 text-[11px] font-mono text-text-3 pt-1">
                  <span>Source: {rec.source}</span>
                  <span>Cross-cutting: {rec.crossCutting}</span>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </motion.div>
  );
}
