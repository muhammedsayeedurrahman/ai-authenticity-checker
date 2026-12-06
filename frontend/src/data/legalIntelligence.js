/**
 * Source-grounded Legal Intelligence data & incident-specific Indian statutory
 * mappings.
 *
 * IMPORTANT:
 * - No fabricated court cases or invented rulings.
 * - International UNODC SHERLOC resources are strictly separated from binding
 *   Indian statutory law and authentic Indian Supreme Court precedents.
 * - All mappings are informational starting references for review by a
 *   qualified Indian legal professional.
 */

export const UNODC_LINKS = {
  caseLaw: 'https://sherloc.unodc.org/cld/v3/sherloc/cldb/index.html',
  legislation: 'https://sherloc.unodc.org/cld/v3/sherloc/legdb/index.html?lng=en',
  scope: 'https://sherloc.unodc.org/cld/en/st/about-us/scope.html',
};

export const INCIDENT_CATEGORIES = [
  {
    id: 'voice_fraud',
    label: 'AI voice impersonation and financial fraud',
    recommendedTrack: 'Report Other Cyber Crime',
    summary: 'Cloned or synthesized voice calls/messages used to deceive a victim into transferring money or disclosing credentials.',
    provisions: [
      {
        code: 'BNS, 2023 — Section 319',
        title: 'Cheating by personation',
        relevance: 'Applies where an actor pretends to be another person (e.g., family member or executive) to deceive.',
        url: 'https://www.indiacode.nic.in/handle/123456789/20062',
      },
      {
        code: 'BNS, 2023 — Section 318(4)',
        title: 'Cheating and dishonestly inducing delivery of property',
        relevance: 'Relevant when voice impersonation resulted in monetary transfer or property loss.',
        url: 'https://www.indiacode.nic.in/handle/123456789/20062',
      },
      {
        code: 'IT Act, 2000 — Section 66D',
        title: 'Cheating by personation using a computer resource',
        relevance: 'Covers electronic communication devices / VoIP / messaging apps used to impersonate.',
        url: 'https://www.indiacode.nic.in/handle/123456789/1999',
      },
      {
        code: 'IT Rules (Amendment) 2026 — G.S.R. 120(E)',
        title: 'Synthetically Generated Information',
        relevance: 'Governs intermediary takedown and labelling obligations for AI-generated / synthetic audio.',
        url: 'https://www.meity.gov.in/',
      },
    ],
    requiredFacts: [
      'Originating phone number, WhatsApp/Telegram handle, or call logs',
      'Date, time, and duration of the call or voice message',
      'Bank transaction UTR / UPI reference IDs if money was transferred',
      'Original unmodified audio file and SHA-256 hash',
    ],
  },
  {
    id: 'video_impersonation',
    label: 'Fake video impersonation',
    recommendedTrack: 'Report Other Cyber Crime',
    summary: 'Deepfake or face-swapped video clips impersonating an individual in public statements, video calls, or scams.',
    provisions: [
      {
        code: 'BNS, 2023 — Section 319',
        title: 'Cheating by personation',
        relevance: 'Impersonating a real individual through manipulated video.',
        url: 'https://www.indiacode.nic.in/handle/123456789/20062',
      },
      {
        code: 'IT Act, 2000 — Section 66C',
        title: 'Identity theft',
        relevance: 'Fraudulent or dishonest use of another person’s unique identifying features or credentials.',
        url: 'https://www.indiacode.nic.in/handle/123456789/1999',
      },
      {
        code: 'IT Act, 2000 — Section 66D',
        title: 'Cheating by personation using a computer resource',
        relevance: 'Impersonation carried out over digital platforms or video conferencing.',
        url: 'https://www.indiacode.nic.in/handle/123456789/1999',
      },
      {
        code: 'IT Rules (Amendment) 2026 — G.S.R. 120(E)',
        title: 'Synthetically Generated Information',
        relevance: 'Supports rapid intermediary takedown notices for synthetic video.',
        url: 'https://www.meity.gov.in/',
      },
    ],
    requiredFacts: [
      'Exact URLs / platform handles where the video was hosted or shared',
      'Screenshots showing publication timestamp and uploader profile',
      'Original downloaded video file and ProofyX frame-risk timeline',
    ],
  },
  {
    id: 'intimate_imagery',
    label: 'Non-consensual or manipulated intimate imagery',
    recommendedTrack: 'Report Cyber Crime related to Women/Child',
    summary: 'Morphed, deepfaked, or non-consensually captured/distributed intimate images or videos.',
    provisions: [
      {
        code: 'IT Act, 2000 — Section 66E',
        title: 'Violation of privacy',
        relevance: 'Capturing, publishing, or transmitting images of private areas without consent.',
        url: 'https://www.indiacode.nic.in/handle/123456789/1999',
      },
      {
        code: 'IT Rules (Amendment) 2026 — G.S.R. 120(E)',
        title: 'Synthetically Generated Information & Expedited Takedown',
        relevance: 'Obligates intermediaries to act rapidly on non-consensual synthetic imagery takedown requests.',
        url: 'https://www.meity.gov.in/',
      },
    ],
    requiredFacts: [
      'Direct URLs / group links where the imagery appeared (for platform removal)',
      'Any extortion/harassment messages or suspect account identifiers',
      'Confirmation of whether the Women/Child track on cybercrime.gov.in applies',
    ],
  },
  {
    id: 'identity_theft',
    label: 'Identity theft',
    recommendedTrack: 'Report Other Cyber Crime',
    summary: 'Unauthorized use of synthetic portraits, cloned voices, or digital identity attributes to open accounts or impersonate.',
    provisions: [
      {
        code: 'IT Act, 2000 — Section 66C',
        title: 'Identity theft',
        relevance: 'Dishonest use of electronic signature, password, or unique identification feature.',
        url: 'https://www.indiacode.nic.in/handle/123456789/1999',
      },
      {
        code: 'IT Act, 2000 — Section 66D',
        title: 'Cheating by personation using a computer resource',
        relevance: 'Deception using stolen identity over electronic networks.',
        url: 'https://www.indiacode.nic.in/handle/123456789/1999',
      },
      {
        code: 'BNS, 2023 — Section 319',
        title: 'Cheating by personation',
        relevance: 'General criminal provision for personation.',
        url: 'https://www.indiacode.nic.in/handle/123456789/20062',
      },
      {
        code: 'IT Rules (Amendment) 2026 — G.S.R. 120(E)',
        title: 'Synthetically Generated Information',
        relevance: 'Intermediary obligations where synthetic likeness is used.',
        url: 'https://www.meity.gov.in/',
      },
    ],
    requiredFacts: [
      'Which identity credentials or likenesses were misused',
      'Affected platform accounts, profile URLs, or KYC records',
      'Timeline of discovery and any financial/reputational impact',
    ],
  },
  {
    id: 'forged_document',
    label: 'Forged or manipulated documents',
    recommendedTrack: 'Report Other Cyber Crime',
    summary: 'Altered invoices, receipts, ID cards, certificates, or financial statements exhibiting compression or editing anomalies.',
    provisions: [
      {
        code: 'BNS, 2023 — Section 336(3)',
        title: 'Forgery for the purpose of cheating',
        relevance: 'Making or altering a false document/electronic record intending it to be used for cheating.',
        url: 'https://www.indiacode.nic.in/handle/123456789/20062',
      },
      {
        code: 'BNS, 2023 — Section 318(4)',
        title: 'Cheating and dishonestly inducing delivery of property',
        relevance: 'Applies when the forged document was used to obtain payment, credit, or property.',
        url: 'https://www.indiacode.nic.in/handle/123456789/20062',
      },
      {
        code: 'IT Act, 2000 — Section 66D',
        title: 'Cheating by personation using a computer resource',
        relevance: 'Relevant if the forged record was transmitted via electronic impersonation.',
        url: 'https://www.indiacode.nic.in/handle/123456789/1999',
      },
    ],
    requiredFacts: [
      'How and from whom the document was received (email headers, chat export)',
      'Specific fields suspected of alteration (amount, date, signature, ID number)',
      'Comparison against any genuine issuer copy or verification portal',
    ],
  },
  {
    id: 'defamation_harassment',
    label: 'Defamation or harassment',
    recommendedTrack: 'Report Other Cyber Crime',
    summary: 'Synthetic images, videos, or audio published to harm reputation, intimidate, or harass an individual.',
    provisions: [
      {
        code: 'BNS, 2023 — Section 356',
        title: 'Defamation',
        relevance: 'Publishing imputations intending or knowing they will harm reputation (supersedes IPC §§499/500).',
        url: 'https://www.indiacode.nic.in/handle/123456789/20062',
      },
      {
        code: 'IT Act, 2000 — Section 66E',
        title: 'Violation of privacy',
        relevance: 'Relevant if private visuals were published without consent.',
        url: 'https://www.indiacode.nic.in/handle/123456789/1999',
      },
      {
        code: 'IT Rules (Amendment) 2026 — G.S.R. 120(E)',
        title: 'Synthetically Generated Information',
        relevance: 'Supports intermediary takedown requests for deceptive synthetic media.',
        url: 'https://www.meity.gov.in/',
      },
    ],
    requiredFacts: [
      'Public links, archived screenshots, and reach/circulation details',
      'Suspect account handles or originating channels',
      'Record of prior platform grievance / takedown tickets filed',
    ],
  },
];

/**
 * Verified Legal Intelligence library entries — strictly source-grounded.
 * Separates Indian binding law / landmark Supreme Court precedent from
 * international comparative UNODC SHERLOC portal collections.
 */
export const LEGAL_INTELLIGENCE_RECORDS = [
  {
    id: 'in-bsa-63',
    title: 'Bharatiya Sakshya Adhiniyam (BSA), 2023 — Section 63',
    citation: 'Act No. 47 of 2023 (supersedes Indian Evidence Act, 1872 §65B)',
    jurisdiction: 'India',
    authorityType: 'Binding Indian Statute',
    courtOrBody: 'Parliament of India',
    date: 'Effective 1 July 2024',
    crimeType: 'Electronic Evidence',
    crossCutting: 'Electronic evidence',
    source: 'India Code',
    sourceUrl: 'https://www.indiacode.nic.in/handle/123456789/20063',
    summary:
      'Governs the admissibility of electronic records as evidence in Indian courts. Requires a structured certificate (Part A by the person in charge of the device and Part B by an expert) documenting the device, process, and hash value.',
    evidencePrinciples:
      'Hash-value integrity (SHA-256), unbroken custody of the original device/file, and a compliant Section 63 certificate are foundational when presenting forensic outputs in court.',
    relevance:
      'Directly relevant to every ProofyX analysis export: preserves why ProofyX records file SHA-256 hashes, timestamps, and model breakdowns, while emphasizing that legal admissibility requires proper certification.',
  },
  {
    id: 'in-sci-arjun-khotkar',
    title: 'Arjun Panditrao Khotkar v. Kailash Kushanrao Gorantyal',
    citation: '(2020) 7 SCC 1 — Supreme Court of India (3-Judge Bench)',
    jurisdiction: 'India',
    authorityType: 'Indian Supreme Court Precedent',
    courtOrBody: 'Supreme Court of India',
    date: '14 July 2020',
    crimeType: 'Electronic Evidence',
    crossCutting: 'Electronic evidence',
    source: 'Supreme Court of India',
    sourceUrl: 'https://main.sci.gov.in/',
    summary:
      'Settled conflicting precedents on electronic evidence certificates under Section 65B(4) of the Indian Evidence Act (now carried forward in BSA, 2023 Section 63). Held that a certificate is a mandatory condition precedent for admitting secondary electronic records, unless the original device itself is produced.',
    evidencePrinciples:
      'Distinguishes primary electronic evidence (original recording/device) from secondary copies (exported clips, screenshots, printouts). Secondary electronic evidence without statutory certification is inadmissible.',
    relevance:
      'Critical for investigators relying on forwarded WhatsApp voice notes, downloaded social-media videos, or printed forensic reports — preserve the original device or secure a compliant Section 63 certificate early.',
  },
  {
    id: 'in-it-rules-2026',
    title: 'IT (Intermediary Guidelines and Digital Media Ethics Code) Amendment Rules, 2026',
    citation: 'Gazette Notification G.S.R. 120(E)',
    jurisdiction: 'India',
    authorityType: 'Binding Indian Regulation',
    courtOrBody: 'Ministry of Electronics and Information Technology (MeitY)',
    date: 'Notified 10 Feb 2026 · Effective 20 Feb 2026',
    crimeType: 'Cybercrime',
    crossCutting: 'Synthetic media & deepfakes',
    source: 'MeitY / Gazette of India',
    sourceUrl: 'https://www.meity.gov.in/',
    summary:
      'Introduces “Synthetically Generated Information” as an explicit regulated category covering AI-generated and manipulated media, establishing provenance labelling and platform takedown obligations for intermediaries.',
    evidencePrinciples:
      'Provenance metadata (e.g., C2PA content credentials), detection logs, and notice-to-takedown timestamps support compliance audits and grievance escalation.',
    relevance:
      'Primary regulatory hook for platform takedown workflows and ProofyX’s Compliance Console SLA tracking.',
  },
  {
    id: 'in-it-act-66cd',
    title: 'Information Technology Act, 2000 — Sections 66C, 66D & 66E',
    citation: 'Act No. 21 of 2000 (as amended)',
    jurisdiction: 'India',
    authorityType: 'Binding Indian Statute',
    courtOrBody: 'Parliament of India',
    date: 'In force (unchanged by BNS transition)',
    crimeType: 'Fraud & Impersonation',
    crossCutting: 'Identity & privacy',
    source: 'India Code',
    sourceUrl: 'https://www.indiacode.nic.in/handle/123456789/1999',
    summary:
      'Section 66C penalizes identity theft; Section 66D penalizes cheating by personation using a computer resource; Section 66E penalizes capturing, publishing, or transmitting private images without consent.',
    evidencePrinciples:
      'Requires connecting the manipulated digital media to electronic communication metadata (IP logs, platform handles, call records) and demonstrating deception or lack of consent.',
    relevance:
      'Core statutory provisions reviewed during deepfake impersonation, voice-clone fraud, and non-consensual synthetic imagery complaints.',
  },
  {
    id: 'unodc-cldb-cybercrime',
    title: 'UNODC SHERLOC — Case Law Database (Cybercrime & Electronic Evidence)',
    citation: 'UNODC Knowledge Management Portal — Official International Index',
    jurisdiction: 'International',
    authorityType: 'Comparative International Resource (Non-binding)',
    courtOrBody: 'UNODC SHERLOC (Multi-jurisdiction)',
    date: 'Continuously updated',
    crimeType: 'Cybercrime',
    crossCutting: 'Electronic evidence',
    source: 'UNODC SHERLOC',
    sourceUrl: UNODC_LINKS.caseLaw,
    summary:
      'Official UNODC portal indexing international court decisions across cybercrime, computer-related fraud, identity misuse, and digital evidence handling. Filterable by country, crime type, and cross-cutting evidentiary issues.',
    evidencePrinciples:
      'Provides comparative international reasoning on chain of custody, cross-border preservation requests, digital forensics attribution, and authentication of electronic records.',
    relevance:
      'Comparative international reference only — not binding Indian law. Use to study how courts worldwide evaluate forensic reliability and cross-border electronic evidence.',
  },
  {
    id: 'unodc-cldb-fraud',
    title: 'UNODC SHERLOC — Computer-Related Fraud & Financial Impersonation Cases',
    citation: 'UNODC Case Law Database — Cybercrime / Fraud Filter',
    jurisdiction: 'International',
    authorityType: 'Comparative International Resource (Non-binding)',
    courtOrBody: 'UNODC SHERLOC (Multi-jurisdiction)',
    date: 'Continuously updated',
    crimeType: 'Fraud & Impersonation',
    crossCutting: 'Financial trails',
    source: 'UNODC SHERLOC',
    sourceUrl: UNODC_LINKS.caseLaw,
    summary:
      'Curated international jurisprudence indexed by UNODC examining computer-enabled fraud, social engineering, forged electronic instructions, and cross-border financial recovery.',
    evidencePrinciples:
      'Highlights the evidentiary gap between algorithmic anomaly detection and proving mens rea / attribution through telecom, banking, and intermediary logs.',
    relevance:
      'Helpful comparative background for corporate fraud investigators and counsel preparing cross-border mutual legal assistance (MLA) or institutional risk reports.',
  },
  {
    id: 'unodc-legdb',
    title: 'UNODC SHERLOC — Legislation Database & Cross-Cutting Scope',
    citation: 'UNODC Statutory Repository',
    jurisdiction: 'International',
    authorityType: 'Comparative International Resource (Non-binding)',
    courtOrBody: 'UNODC SHERLOC',
    date: 'Continuously updated',
    crimeType: 'Cybercrime',
    crossCutting: 'Synthetic media & deepfakes',
    source: 'UNODC SHERLOC',
    sourceUrl: UNODC_LINKS.legislation,
    summary:
      'Official UNODC database of national cybercrime, fraud, and electronic-evidence statutes worldwide, organized by crime type and cross-cutting legal themes.',
    evidencePrinciples:
      'Enables side-by-side statutory comparison when suspects, hosting platforms, or victims span multiple jurisdictions.',
    relevance:
      'Use alongside Indian primary statutes (BNS 2023, IT Act 2000, BSA 2023) when an investigation involves foreign intermediaries or cross-border actors.',
  },
];
