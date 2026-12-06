import React, { useState, useCallback, useMemo } from 'react';
import { ExternalLink, AlertCircle, CheckSquare, Scale } from 'lucide-react';
import { Link } from 'react-router-dom';
import { forensicApi } from '../services/api';
import useToastStore from '../store/useToastStore';
import { INCIDENT_CATEGORIES } from '../data/legalIntelligence';

const ID_PROOF_MAX_BYTES = 5 * 1024 * 1024;
const ID_PROOF_TYPES = new Set(['image/jpeg', 'image/png']);

export default function ComplaintForm({ analysis, fileName, onDone, onCancel }) {
  const [form, setForm] = useState({
    incidentType: 'voice_fraud',
    name: '',
    phone: '',
    email: '',
    address: '',
    incidentDescription: '',
  });
  const [idProof, setIdProof] = useState(null);
  const [idProofError, setIdProofError] = useState('');
  const [isGenerating, setIsGenerating] = useState(false);

  const selectedIncident = useMemo(
    () => INCIDENT_CATEGORIES.find((c) => c.id === form.incidentType) || INCIDENT_CATEGORIES[0],
    [form.incidentType],
  );

  const handleChange = useCallback((field) => (e) => {
    setForm((prev) => ({ ...prev, [field]: e.target.value }));
  }, []);

  const handleIdProofChange = useCallback((e) => {
    const file = e.target.files?.[0] || null;
    if (!file) {
      setIdProof(null);
      setIdProofError('');
      return;
    }
    if (!ID_PROOF_TYPES.has(file.type)) {
      setIdProof(null);
      setIdProofError('Must be a JPG or PNG image.');
      return;
    }
    if (file.size > ID_PROOF_MAX_BYTES) {
      setIdProof(null);
      setIdProofError('Must be under 5MB.');
      return;
    }
    setIdProofError('');
    setIdProof(file);
  }, []);

  const handleGenerate = async (e) => {
    e.preventDefault();
    if (!form.name.trim() || !analysis) return;
    setIsGenerating(true);
    try {
      const { blob, filename } = await forensicApi.generateComplaint(analysis, fileName, form, idProof);
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
      useToastStore.getState().addToast('Complaint worksheet generated', 'success');
      onDone?.();
    } catch (err) {
      useToastStore.getState().addToast(
        err.response?.data?.detail || 'Could not generate complaint document',
        'error',
      );
    } finally {
      setIsGenerating(false);
    }
  };

  return (
    <form onSubmit={handleGenerate} className="space-y-4">
      {/* Step 1: Incident Classification */}
      <div className="space-y-2">
        <label className="label-tag block">1. Select Incident Category *</label>
        <select
          value={form.incidentType}
          onChange={handleChange('incidentType')}
          className="field-input text-sm"
          aria-label="Incident category"
        >
          {INCIDENT_CATEGORIES.map((cat) => (
            <option key={cat.id} value={cat.id}>
              {cat.label}
            </option>
          ))}
        </select>
        <p className="text-xs text-text-2">{selectedIncident.summary}</p>
      </div>

      {/* Incident-Specific Potentially Relevant Statutory Provisions */}
      <div className="inset-panel p-3.5 space-y-3">
        <div className="flex items-center justify-between flex-wrap gap-2">
          <span className="text-xs font-semibold text-text-1">
            Potentially Relevant Indian Provisions ({selectedIncident.provisions.length})
          </span>
          <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-bg-card border border-border-dim text-text-2">
            Portal track: {selectedIncident.recommendedTrack}
          </span>
        </div>

        <div className="space-y-2">
          {selectedIncident.provisions.map((prov) => (
            <div
              key={prov.code}
              className="p-2.5 rounded-md bg-bg-card border border-border-dim flex items-start justify-between gap-3"
            >
              <div className="space-y-0.5">
                <p className="text-xs font-mono font-semibold text-text-1">
                  {prov.code} <span className="font-sans font-medium text-text-2">— {prov.title}</span>
                </p>
                <p className="text-[11.5px] text-text-2 leading-snug">{prov.relevance}</p>
              </div>
              <a
                href={prov.url}
                target="_blank"
                rel="noopener noreferrer"
                className="text-[11px] font-medium text-accent hover:underline inline-flex items-center gap-1 flex-shrink-0"
              >
                Statute
                <ExternalLink size={11} />
              </a>
            </div>
          ))}
        </div>

        {/* Missing / Supporting Facts Checklist */}
        <div className="pt-2 border-t border-border-dim space-y-1.5">
          <p className="label-tag flex items-center gap-1.5">
            <CheckSquare size={11} />
            Facts &amp; Evidence to Document Before Filing
          </p>
          <ul className="space-y-1 text-xs text-text-2 list-disc pl-4">
            {selectedIncident.requiredFacts.map((fact) => (
              <li key={fact}>{fact}</li>
            ))}
          </ul>
        </div>

        {/* Mandatory Legal Review Disclaimer */}
        <div className="pt-2 border-t border-border-dim flex items-start justify-between gap-2 text-[11px] text-text-3">
          <span className="inline-flex items-start gap-1.5 leading-relaxed">
            <AlertCircle size={12} className="flex-shrink-0 mt-0.5 text-risk-caution" />
            Starting reference only — must be reviewed by a qualified Indian legal professional. ProofyX does not determine whether an offence occurred.
          </span>
          <Link to="/legal" className="text-accent hover:underline inline-flex items-center gap-1 flex-shrink-0 font-medium">
            <Scale size={11} />
            Research
          </Link>
        </div>
      </div>

      {/* Step 2: Complainant Details */}
      <div className="space-y-3 pt-1">
        <span className="label-tag block">2. Complainant Details (For Printable Worksheet)</span>

        <div>
          <label className="text-xs mb-1 block text-text-2">Full Name *</label>
          <input
            type="text"
            required
            value={form.name}
            onChange={handleChange('name')}
            className="field-input text-sm"
            placeholder="Your full name"
          />
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <div>
            <label className="text-xs mb-1 block text-text-2">Phone</label>
            <input
              type="tel"
              value={form.phone}
              onChange={handleChange('phone')}
              className="field-input text-sm"
              placeholder="Phone number"
            />
          </div>
          <div>
            <label className="text-xs mb-1 block text-text-2">Email</label>
            <input
              type="email"
              value={form.email}
              onChange={handleChange('email')}
              className="field-input text-sm"
              placeholder="Email address"
            />
          </div>
        </div>

        <div>
          <label className="text-xs mb-1 block text-text-2">Address</label>
          <textarea
            value={form.address}
            onChange={handleChange('address')}
            rows={2}
            className="field-input text-sm resize-none"
            placeholder="Your address"
          />
        </div>

        <div>
          <label className="text-xs mb-1 block text-text-2">Government ID Proof (Aadhaar / PAN / Passport)</label>
          <input
            type="file"
            accept="image/jpeg,image/png"
            onChange={handleIdProofChange}
            className="field-input text-sm file:mr-3 file:py-1 file:px-2.5 file:rounded file:border-0 file:text-xs file:bg-bg-inset file:text-text-2"
          />
          {idProofError ? (
            <p className="text-xs mt-1 text-risk-critical">{idProofError}</p>
          ) : (
            <p className="text-xs mt-1 text-text-3">
              JPG or PNG, under 5MB — required on cybercrime.gov.in in Complainant Details.
              {idProof && <span className="text-risk-clear"> {idProof.name} attached.</span>}
            </p>
          )}
        </div>

        <div>
          <label className="text-xs mb-1 block text-text-2">Incident Description (optional)</label>
          <textarea
            value={form.incidentDescription}
            onChange={handleChange('incidentDescription')}
            rows={3}
            className="field-input text-sm resize-none"
            placeholder="Describe where and how you encountered the content, suspect handles/URLs, timestamps, and any financial or reputational harm."
          />
        </div>
      </div>

      <div className="flex justify-end gap-2 pt-2">
        {onCancel && (
          <button type="button" onClick={onCancel} className="btn-ghost text-xs">
            Cancel
          </button>
        )}
        <button
          type="submit"
          disabled={isGenerating || !form.name.trim()}
          className="btn-primary text-xs"
        >
          {isGenerating ? 'Generating Worksheet…' : 'Generate Complaint Worksheet'}
        </button>
      </div>
    </form>
  );
}
