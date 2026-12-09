# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in **ProofyX** (`ai-authenticity-checker`), please report it responsibly rather than opening a public issue.

1. Use GitHub's **Private Vulnerability Reporting** under the repository's **Security → Advisories** tab, or contact the repository maintainer directly.
2. Include a clear description of the issue, reproduction steps, affected files or endpoints, and potential impact.
3. We aim to acknowledge reports within 48 hours and coordinate a fix before public disclosure.

## Media Handling & Privacy Architecture

- **Zero Disk Retention for Uploaded Media:** Uploaded images, videos, audio clips, and documents are analyzed in temporary memory and discarded immediately after processing.
- **Metadata-Only History:** Only analysis metadata (risk scores, timestamps, file name, and SHA-256 hash) is stored in local workspace history.
- **API Authentication & Rate Limiting:** Production deployments support rotating API keys (`PROOFYX_API_KEY_*`), SlowAPI rate limits, and strict HTTP security headers.
- **No Legal Advice:** Forensic scores and statutory mappings are investigative intelligence tools to support human and legal review—not definitive standalone proof.
