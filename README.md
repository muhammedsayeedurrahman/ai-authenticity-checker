---
title: ProofyX
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7861
pinned: false
short_description: Multimodal AI deepfake, manipulation & forensic verification platform
---

# 🛡️ ProofyX — Multimodal AI Authenticity & Deepfake Forensics Platform

[![CI](https://github.com/muhammedsayeedurrahman/ai-authenticity-checker/actions/workflows/ci.yml/badge.svg)](https://github.com/muhammedsayeedurrahman/ai-authenticity-checker/actions/workflows/ci.yml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-009688.svg?style=flat&logo=fastapi)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18.x-61DAFB.svg?style=flat&logo=react)](https://react.dev)
[![Vite](https://img.shields.io/badge/Vite-6.x-646CFF.svg?style=flat&logo=vite)](https://vitejs.dev)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB.svg?style=flat&logo=python)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<p align="center">
  <img src="frontend/public/forensic-core-poster.jpg" alt="ProofyX 3D Forensic Evidence Core" width="100%" />
</p>

> **ProofyX** is a multimodal digital forensics and media authenticity intelligence platform engineered to investigate synthetic imagery, deepfake videos, cloned speech, manipulated documents, and cross-modal media packages. It pairs multi-model explainability (Grad-CAM saliency heatmaps, 2D FFT spectral inspection, Error Level Analysis, and cryptographic SHA-256 hashing) with a source-grounded **Legal Intelligence** workspace and incident-specific cybercrime complaint preparation.

---

## 📑 Table of Contents

- [Key Architecture & Capabilities](#-key-architecture--capabilities)
- [System Architecture](#-system-architecture)
- [Detection Modalities & How It Works](#-detection-modalities--how-it-works)
  - [1. Image Forensics & Deepfake Detection](#1-image-forensics--deepfake-detection)
  - [2. Video Deepfake & Frame Temporal Analysis](#2-video-deepfake--frame-temporal-analysis)
  - [3. Audio & Voice Cloning Detection](#3-audio--voice-cloning-detection)
  - [4. Document & Text Authenticity Analysis](#4-document--text-authenticity-analysis)
  - [5. Multimodal Cross-Modal Fusion](#5-multimodal-cross-modal-fusion)
  - [6. Automated Cyber Complaint & Evidence Reports](#6-automated-cyber-complaint--evidence-reports)
- [Deep Learning Ensemble & Model Registry](#-deep-learning-ensemble--model-registry)
- [Project Directory Structure](#-project-directory-structure)
- [Quick Start & Installation](#-quick-start--installation)
  - [Prerequisites](#prerequisites)
  - [Local Setup](#local-setup)
  - [Running Backend & Frontend](#running-backend--frontend)
  - [Docker & Container Deployment](#docker--container-deployment)
- [API Reference & Endpoints](#-api-reference--endpoints)
  - [Authentication](#authentication)
  - [REST Endpoints Overview](#rest-endpoints-overview)
  - [Example Requests & Payloads](#example-requests--payloads)
- [Environment Configuration](#-environment-configuration)
- [Testing & Quality Assurance](#-testing--quality-assurance)
- [Security, Rate Limiting & Deployment](#-security-rate-limiting--deployment)
- [License & Contributions](#-license--contributions)

---

## 🌟 Key Architecture & Capabilities

- **Multi-Model Neural Ensemble**: Combines Vision Transformers (ViT), EfficientNet-B4, Self-Supervised DINOv2 representations, 2D FFT Frequency CNNs, Face-specialized deepfake detectors, and a learned Fusion MLP.
- **CorefakeNet Fast Inference Engine**: Single unified architecture featuring 5 attention-fused spatial and frequency heads for lightning-fast edge or high-throughput batch detection.
- **Forensic Explainability & Visual Evidence**:
  - **Grad-CAM**: Generates class activation maps localizing altered facial features or manipulated pixel regions.
  - **Error Level Analysis (ELA)**: Surfaces differential compression anomalies across different image segments.
  - **Frequency Domain Spectral Analysis**: Fast Fourier Transform (FFT) high-frequency artifact isolation showing GAN/diffusion generator grid fingerprints.
  - **Metadata & EXIF Extraction**: Checks camera serials, editing software signatures, thumbnail inconsistencies, and GPS integrity.
- **Multimodal Video & Audio Pipelines**:
  - Uniform / Face-targeted keyframe extraction, temporal consistency tracking, and optical flow inspection.
  - Mel-spectrogram spectral flux, pitch jitter, voice shimmer, harmonic-to-noise ratio (HNR), and synthetic voice detector CNN.
- **AI Document & Text Authenticity**:
  - Scans PDF, DOCX, and TXT files.
  - Statistical burstiness, perplexity heuristics, stylometric vocabulary distribution, repetition metrics, and structural integrity checks.
- **Legal Intelligence & Incident-Specific Complaint Workbench**:
  - Dedicated `/legal` research module clearly separating **binding Indian statutory references** (BNS 2023, IT Act 2000, BSA 2023 §63, IT Rules 2026) from **non-binding comparative international resources** (UNODC SHERLOC).
  - Incident-specific statutory mapping in the Complaint Workbench with missing-facts checklists, cryptographic SHA-256 digests, and printable `cybercrime.gov.in` worksheets.
- **Obsidian Carbon & Optical Telemetry Interface**:
  - **Backend**: FastAPI 0.104+ with asynchronous SQLite/SQLAlchemy ORM, SlowAPI rate-limiting, and Pydantic v2 schemas.
  - **Frontend**: React 18 SPA built with Vite 6, Tailwind CSS, GSAP, Framer Motion, and Lucide icons featuring a looping 3D Forensic Core hero, fanned 6-stage deck, interactive Optical Telemetry Console preview, Priority Review Queue dashboard, and Dark/Light theme toggle.
- **Transparent Evaluation Boundaries**:
  - CorefakeNet measured **82.5% accuracy** on a held-out evaluation set of 332 portraits; document ELA screening is marked experimental. All scores are presented as investigative intelligence to support human and legal review—not definitive standalone proof.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    Client[Client / Web Browser / API Consumer] -->|HTTP / REST + JSON| ReverseProxy[Reverse Proxy / CORS / Security Middleware]
    ReverseProxy --> FastAPI[FastAPI Server :7861]

    subgraph API_Layer ["API & Ingestion Layer (/api/v1)"]
        FastAPI --> AuthGuard[API Key Validator & Rate Limiter]
        AuthGuard --> Routes[Route Handlers]
        Routes --> R_Img["/analyze/image"]
        Routes --> R_Vid["/analyze/video"]
        Routes --> R_Aud["/analyze/audio"]
        Routes --> R_Doc["/analyze/document"]
        Routes --> R_Multi["/analyze/multimodal"]
        Routes --> R_Comp["/complaint/generate"]
        Routes --> R_Hist["/history"]
    end

    subgraph Forensic_Pipeline ["Multimodal Analysis Pipeline"]
        R_Img --> PipeImg[Image Analysis Pipeline]
        R_Vid --> PipeVid[Video Analyzer & Frame Sampler]
        R_Aud --> PipeAud[Audio Analyzer & Spectrogram Engine]
        R_Doc --> PipeDoc[Document Parser & Stylometric NLP]
        R_Multi --> PipeMulti[Cross-Modal Fusion Engine]

        PipeImg --> ExifEng[EXIF & Metadata Forensics]
        PipeImg --> ElaEng[Error Level Analysis - ELA]
        PipeImg --> FFT2D[2D Spectral FFT Analyzer]
        PipeImg --> CamGen[Grad-CAM Saliency Engine]
    end

    subgraph Model_Zoo ["Model Registry (core_models/)"]
        PipeImg --> ViT[ViT Transformer]
        PipeImg --> EffNet[EfficientNet-B4]
        PipeImg --> Dino[DINOv2 Self-Supervised]
        PipeImg --> FaceNet[Face Manipulation Model]
        PipeImg --> FreqCNN[Frequency CNN]
        PipeImg --> Corefake[CorefakeNet Unified]
        Corefake --> FuseMLP[Fusion MLP]
    end

    subgraph Data_Export ["Persistence & Reporting Layer"]
        PipeDoc & PipeImg & PipeVid & PipeAud --> DB[(SQLite / Alembic History DB)]
        R_Comp --> LegalEngine[Legal Complaint & PDF Evidence Generator]
        LegalEngine --> DocxPdf[Court-Admissible PDF / JSON Report]
    end
```

---

## 🔬 Detection Modalities & How It Works

### 1. Image Forensics & Deepfake Detection
- **Ensemble Mode**: Ingests raster images (JPEG, PNG, WebP, TIFF). Concurrently runs ViT, EfficientNet-B4, DINOv2, Face Deepfake Detector, and Frequency CNN. Feature embeddings or raw prediction logits are combined via an adaptive Fusion MLP to deliver a calibrated confidence score (0.0 to 1.0).
- **CorefakeNet Mode**: High-efficiency unified backbone routing images into dual-domain attention blocks (spatial RGB + frequency DCT/FFT) for real-time validation.
- **Explainability Suite**:
  - **Grad-CAM**: Visualizes internal activations in the final convolutional / self-attention layers to pinpoint facial warping, boundary blending, or generated artifacts.
  - **ELA (Error Level Analysis)**: Recompresses image at known quality factor and extracts error differential. Resaved spliced elements illuminate brightly against the background.
  - **FFT Spectrum**: Plots radially averaged power spectrums to spot grid patterns typical of upsampling deconvolution operations in generative diffusion/GAN models.

### 2. Video Deepfake & Frame Temporal Analysis
- Extracts keyframes at adaptive or user-specified frame rates (e.g. 1 to 8 FPS).
- Utilizes OpenCV face detectors to locate and track facial regions across frames.
- Analyzes intra-frame spatial authenticity and inter-frame temporal consistency, identifying unnatural blinking, jitter, boundary shearing, or fluctuating lighting artifacts.
- Returns comprehensive timeline breakdowns, frame-by-frame anomalies, and flagged high-risk segments.

### 3. Audio & Voice Cloning Detection
- Audio files (WAV, MP3, AAC, FLAC, OGG) are processed through librosa / soundfile.
- Computes log-mel spectrograms, spectral centroid, spectral rolloff, zero-crossing rates, and harmonic-to-noise ratio (HNR).
- Assesses voice micro-tremors, pitch stability, and unnatural phase discontinuity common to text-to-speech (TTS) and voice conversion models (e.g. ElevenLabs, Tortoise, VITS).

### 4. Document & Text Authenticity Analysis
- Parses PDF, DOCX, and raw text files.
- Extracts statistical and structural indicators:
  - **Perplexity & Burstiness**: Measures sentence length variance and semantic predictability characteristic of LLM generation (ChatGPT, Claude, Gemini).
  - **Lexical Diversity**: Shannon entropy, Type-Token Ratio (TTR), and vocabulary richness.
  - **Syntactic Repetition**: Detects algorithmic transitional phrases and uniform clause distribution.
  - **Document Metadata**: Flags author mismatch, editing software signatures, creation date anomalies, and embedded object tampering.

### 5. Multimodal Cross-Modal Fusion
- Ingests multimedia packages combining video, speech, and accompanying metadata.
- Evaluates cross-modal coherence:
  - Audio-to-video synchronization (lip-sync alignment).
  - Emotional congruency between acoustic valence and facial expressions.
  - Semantic consistency between detected speech transcripts and visual context.

### 6. Automated Cyber Complaint & Evidence Reports
- Transforms forensic findings into structured legal cyber complaints.
- Automatically cites relevant legal sections (e.g., Information Technology Act, IPC/BNS provisions).
- Calculates cryptographic verification hashes (SHA-256) of input files.
- Bundles full diagnostic metrics, model predictions, timestamps, and Grad-CAM heatmaps into a downloadable PDF / DOCX evidence dossier.

---

## 🧠 Deep Learning Ensemble & Model Registry

Weights reside in the `models/` directory. ProofyX includes automatic graceful fallback: if a weight file is missing, the system warns in logs, adjusts ensemble weights dynamically, and continues running without interruption.

| Model Checkpoint | Architecture | Focus Domain | Fallback Behavior |
|------------------|--------------|--------------|-------------------|
| `vit_base_patch16_224` | Vision Transformer | Global semantic & context manipulation | Downloaded from HuggingFace Hub on initial boot |
| `efficientnet_auth_model.pth` | EfficientNet-B4 | Fine-grained artifact & texture analysis | Heuristic spatial baseline |
| `dinov2_auth_model.pth` | DINOv2 ViT-B/14 | Self-supervised structural representation | Excluded from ensemble if missing |
| `image_face_model.pth` | Specialized ResNet/MobileNet | Facial deepfake & swap boundary cues | Full-image models run |
| `frequency.pth` | Dual-Stream Frequency CNN | 2D Fourier / DCT domain artifact scan | FFT mathematical fallback |
| `fusion_mlp.pth` | Multi-Layer Perceptron | Learned weighted ensemble fusion | Weighted soft-voting average |
| `corefakenet.pth` | Unified 5-Head Backbone | Fast single-pass multi-artifact detection | Standard ensemble |

---

## 📁 Project Directory Structure

```
ai-authenticity-checker/
├── main.py                     # Primary FastAPI application entry point & SPA mount
├── run_dev.py                  # Concurrent dev runner (FastAPI :7861 + Vite :5173)
├── requirements.txt            # Production Python dependencies
├── requirements-dev.txt        # Development, testing, and linting tools
├── requirements-deploy.txt     # Cloud container deployment dependencies
├── Dockerfile                  # Production-ready multi-stage container build
├── docker-compose.yml          # Container orchestration service definitions
├── alembic.ini                 # Database migration config
├── .env.example                # Template of all configurable environment parameters
│
├── api/                        # REST API routing and contract validation
│   ├── routes.py               # All endpoint definitions (/analyze/*, /complaint/*, /history)
│   ├── schemas.py              # Pydantic validation schemas & API envelope definitions
│   └── __init__.py
│
├── core/                       # Core orchestration, business logic, and security
│   ├── config.py               # Centralized settings & environment loader
│   ├── pipeline.py             # Model inference registry, loader & orchestration
│   ├── secrets.py              # Multi-tier rotating API key pool manager
│   ├── metadata.py             # EXIF, ELA, and media metadata forensic extraction
│   ├── cyber_complaint.py      # Automated statutory cybercrime complaint generator
│   ├── reports.py              # Forensic report compiler & PDF evidence packager
│   ├── auth.py                 # Security headers, auth checks, and request filters
│   └── types.py                # Core enums, data contracts, and dataclasses
│
├── core_models/                # PyTorch neural network model definitions
│   ├── corefakenet.py          # Unified multi-head attention architecture
│   ├── dinov2_auth_model.py    # DINOv2 downstream authenticity head
│   ├── efficientnet_auth.py    # EfficientNet-B4 authenticity classification head
│   ├── frequency_cnn.py        # 2D spectral Fourier convolutional neural network
│   └── fusion_mlp.py           # Learned multi-model decision fusion network
│
├── pipeline/                   # Specialized media modality processors
│   ├── video_analyzer.py       # Keyframe sampling, face tracking & temporal stability
│   └── audio_analyzer.py       # Mel-spectrogram generation, pitch & voice clone detection
│
├── db/                         # Database models, connection pool, and migrations
│   ├── database.py             # Asynchronous SQLAlchemy database engine & session maker
│   └── models.py               # Analysis history, audit logs, and feedback tables
│
├── frontend/                   # Modern React SPA client
│   ├── package.json            # Node.js dependencies and build scripts
│   ├── vite.config.js          # Vite build tool with proxy to FastAPI backend (:7861)
│   ├── tailwind.config.js      # Custom forensic theme styling
│   └── src/
│       ├── pages/              # Primary route views
│       │   ├── Landing.jsx            # Looping 3D video hero, stage deck & optical telemetry preview
│       │   ├── Dashboard.jsx          # Priority Review Queue & sample-scoped overview
│       │   ├── ImageAnalysis.jsx      # Image upload, ELA, FFT, Grad-CAM viewer
│       │   ├── VideoAnalysis.jsx      # Video upload, keyframe visualizer & risk graph
│       │   ├── AudioAnalysis.jsx      # Audio upload, waveform & spectrogram charts
│       │   ├── DocumentAnalysis.jsx   # Experimental ELA & ID document screening
│       │   ├── Multimodal.jsx         # Cross-modal correlation & synchronization
│       │   ├── LegalIntelligence.jsx  # Indian statutory references vs. UNODC SHERLOC research
│       │   ├── CyberComplaint.jsx     # Incident-specific statutory complaint workbench
│       │   ├── History.jsx            # Searchable historical forensic records
│       │   └── SystemStatus.jsx       # Live loaded models & hardware status
│       ├── components/                # ForensicCoreVideo, ForensicStageDeck, OpticalTelemetryShowcase, Sidebar, etc.
│       ├── data/                      # Source-grounded legal intelligence reference datasets
│       ├── store/                     # Zustand stores (forensic state & Dark/Light theme)
│       └── services/                  # Axios API consumer clients
│
├── models/                     # PyTorch model weights (.pth) (Git-ignored)
└── tests/                      # Pytest automated test suite
```

---

## 🚀 Quick Start & Installation

### Prerequisites
- **Python**: Version `3.10` or higher
- **Node.js**: Version `18.x` or higher (with `npm`)
- **Git**
- *(Optional)* NVIDIA GPU with CUDA 11.8+ for accelerated inference.

---

### Local Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/muhammedsayeedurrahman/ai-authenticity-checker.git
   cd ai-authenticity-checker
   ```

2. **Configure Python Virtual Environment**:
   ```bash
   # Windows (PowerShell)
   python -m venv .venv
   .venv\Scripts\Activate.ps1

   # Linux / macOS
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Install Frontend Dependencies**:
   ```bash
   cd frontend
   npm install
   cd ..
   ```

5. **Set Up Environment Variables**:
   ```bash
   # Copy template
   cp .env.example .env
   ```
   *(Edit `.env` to supply optional API keys, HuggingFace tokens, or custom ports).*

---

### Running Backend & Frontend

#### Method A: Unified One-Command Development (Recommended)
ProofyX includes a dedicated process runner that automatically spins up both the FastAPI backend and the Vite frontend simultaneously:

```bash
python run_dev.py
```

- **Web Application**: [http://localhost:5173](http://localhost:5173) (Vite hot-reloading dev server)
- **API Documentation (Swagger UI)**: [http://127.0.0.1:7861/docs](http://127.0.0.1:7861/docs)
- **REST API Base**: [http://127.0.0.1:7861/api/v1](http://127.0.0.1:7861/api/v1)

---

#### Method B: Running Services Individually

**Terminal 1 — FastAPI Backend**:
```bash
python main.py
# Or using Uvicorn directly
uvicorn main:app --host 127.0.0.1 --port 7861 --reload
```

**Terminal 2 — React Vite Frontend**:
```bash
cd frontend
npm run dev
```

---

#### Method C: Single-Process Production Mode
Compile the frontend into optimized static assets served directly by FastAPI:

```bash
cd frontend
npm run build
cd ..
python main.py
```
Open [http://127.0.0.1:7861](http://127.0.0.1:7861) to access the complete application served from a single port.

---

### Docker & Container Deployment

Build and run using the included multi-stage Dockerfile and Docker Compose:

```bash
# Build and start services in background
docker compose up --build -d

# View live container logs
docker compose logs -f

# Stop containers
docker compose down
```

Or run standalone:
```bash
docker build -t proofyx:latest .
docker run -d -p 7861:7861 --name proofyx --env-file .env -v ./models:/app/models:ro proofyx:latest
```

---

## 📡 API Reference & Endpoints

All responses follow the unified standard **Envelope Response Pattern**:

```json
{
  "success": true,
  "data": { ... },
  "error": null,
  "message": "Analysis completed successfully"
}
```

### Authentication
If configured via `PROOFYX_API_KEY_1` in `.env`, include the key in the request header:
```http
X-API-Key: your_secure_api_key_here
```
*(If no API keys are set in `.env`, the server operates in permissive development mode).*

---

### REST Endpoints Overview

| Method | Endpoint | Description |
|:------:|:---------|:------------|
| `GET` | `/api/v1/health` | Service health status, GPU availability, and uptime. |
| `GET` | `/api/v1/models/status` | List all loaded, active, and fallback model weights. |
| `POST` | `/api/v1/analyze/image` | Upload image for multi-model deepfake and ELA analysis. |
| `POST` | `/api/v1/analyze/video` | Upload video for frame extraction and temporal consistency check. |
| `POST` | `/api/v1/analyze/audio` | Upload audio for voice clone and synthetic speech detection. |
| `POST` | `/api/v1/analyze/document` | Upload PDF/DOCX/TXT for AI stylometry and metadata inspection. |
| `POST` | `/api/v1/analyze/multimodal` | Unified multipart analysis for complex media packages. |
| `POST` | `/api/v1/complaint/generate` | Build a printable cyber-crime complaint worksheet (multipart form) from an analysis result you already hold. Returns HTML, or PDF when WeasyPrint is installed. Nothing is filed for you. |
| `GET` | `/api/v1/history` | List recent analyses (`limit` 1-100, optional `media_type` filter), scoped to the caller's organization or user. |
| `GET` | `/api/v1/history/{id}` | Retrieve the full result of one analysis, scoped to the caller's organization. |

#### Compliance & Organization Endpoints

Mounted under `/api/v1/compliance`. See [docs/COMPLIANCE.md](docs/COMPLIANCE.md) for the labeling, SLA and audit model.

| Method | Endpoint | Description |
|:------:|:---------|:------------|
| `POST` | `/api/v1/compliance/content` | Ingest one piece of platform content: run detection, store a compliance label, and open an SLA clock when it is flagged. |
| `POST` | `/api/v1/compliance/content/{label_id}/action` | Record a human moderation action on a label. ProofyX never takes content down automatically. |
| `GET` | `/api/v1/compliance/sla` | List the organization's SLA clocks (optional `status` filter). |
| `GET` | `/api/v1/compliance/audit-log` | Organization audit trail with hash-chain verification. |
| `POST` | `/api/v1/compliance/orgs` | Create an organization; the caller becomes its owner. |
| `GET` | `/api/v1/compliance/orgs/me` | List organizations the caller belongs to. |
| `POST` / `GET` | `/api/v1/compliance/orgs/{org_id}/api-keys` | Issue an org-scoped API key (full token shown once) / list keys (prefix only). |
| `POST` | `/api/v1/compliance/orgs/{org_id}/api-keys/{key_id}/revoke` | Revoke an API key. |
| `POST` / `GET` | `/api/v1/compliance/orgs/{org_id}/webhooks` | Register a webhook endpoint (SSRF-validated URL) / list endpoints. |
| `POST` | `/api/v1/compliance/orgs/{org_id}/webhooks/{endpoint_id}/revoke` | Revoke a webhook endpoint. |
| `POST` | `/api/v1/compliance/orgs/{org_id}/webhooks/{endpoint_id}/test` | Send a synchronous test delivery. |
| `GET` | `/api/v1/compliance/orgs/{org_id}/webhooks/deliveries` | List webhook delivery attempts. |

---

### Example Requests & Payloads

#### 1. Analyze an Image
```bash
curl -X POST "http://127.0.0.1:7861/api/v1/analyze/image" \
  -H "X-API-Key: test_key" \
  -F "file=@sample_photo.jpg" \
  -F "mode=ensemble" \
  -F "generate_cam=true"
```

**Sample Response**:
```json
{
  "success": true,
  "data": {
    "authenticity_score": 0.12,
    "verdict": "Likely Manipulated / AI-Generated",
    "confidence": 0.88,
    "model_breakdown": {
      "vit": 0.08,
      "efficientnet": 0.14,
      "dinov2": 0.11,
      "frequency_cnn": 0.15
    },
    "gradcam_base64": "data:image/png;base64,iVBORw0KGgo...",
    "ela_metrics": {
      "mean_difference": 14.82,
      "anomaly_detected": true
    },
    "exif_forensics": {
      "software": "Adobe Photoshop 2024 / Generative Fill",
      "flagged": true
    }
  },
  "error": null
}
```

#### 2. Analyze an Audio File
```bash
curl -X POST "http://127.0.0.1:7861/api/v1/analyze/audio" \
  -F "file=@voice_recording.wav"
```

#### 3. Generate a Cybercrime Complaint Dossier
```bash
curl -X POST "http://127.0.0.1:7861/api/v1/complaint/generate" \
  -H "X-API-Key: test_key" \
  -F 'analysis={"verdict":"AI_GENERATED","risk_percent":91.2,"confidence":"HIGH","media_type":"video"}' \
  -F "name=Jane Doe" \
  -F "incident_type=video_impersonation" \
  -F "incident_description=Synthetic deepfake video circulated without consent on social media." \
  -F "id_proof=@aadhaar.jpg" \
  -o cyber_complaint.html
```

`analysis` is the JSON result of an earlier analysis (a string form field), `name` is required, and `id_proof` is an optional JPG/PNG under 5 MB. `incident_type` is one of `voice_fraud`, `video_impersonation`, `intimate_imagery`, `identity_theft`, `forged_document`, `defamation_harassment` (default `general`). The response is the document itself (HTML, or PDF when WeasyPrint is installed), not a JSON envelope.

---

## ⚙️ Environment Configuration

Configure application behavior via the `.env` file (see `.env.example` for a template). Values shown are the defaults the code uses when a variable is unset:

```ini
# --- Server & Networking ---
CORS_ORIGINS=http://localhost:5173,http://localhost:7861,http://127.0.0.1:5173,http://127.0.0.1:7861
CORS_ORIGINS_REGEX=https://.*\.vercel\.app

# --- API Security & Authentication ---
PROOFYX_API_KEY_1=your-primary-secret-api-key
PROOFYX_API_KEY_2=your-backup-secret-api-key
SUPABASE_JWT_SECRET=                # validates Supabase Auth JWTs
PROOFYX_WEBHOOK_SECRET_KEY=         # Fernet key; if unset, an ephemeral key is used and webhook secrets do not survive a restart

# --- Model & HuggingFace Hub ---
HF_TOKEN_1=your_huggingface_read_token
BING_VISUAL_SEARCH_API_KEY=         # optional; enables the Reverse Image Search checkbox

# --- Processing Timeouts (Seconds) ---
PROOFYX_TIMEOUT_IMAGE=60
PROOFYX_TIMEOUT_VIDEO=600
PROOFYX_TIMEOUT_AUDIO=90
PROOFYX_TIMEOUT_MULTIMODAL=600
PROOFYX_MAX_CONCURRENT=1

# --- Compliance SLA Monitor ---
PROOFYX_SLA_MONITOR_ENABLED=1       # set to 0 to disable the background monitor
PROOFYX_SLA_POLL_SECONDS=60

# --- Database ---
DATABASE_URL=sqlite+aiosqlite:///proofyx_history.db   # postgres:// URLs are converted to asyncpg
```

> **Not environment variables:** the server always listens on `0.0.0.0:7861` (set in `main.py`); the compute device and models directory come from `device` and `models_dir` in `configs/models.json` (`device` accepts `cpu`, `cuda` or `auto`); and rate limits are set per route in `api/routes.py` (10-30 requests/minute per client IP).

---

## 🧪 Testing & Quality Assurance

ProofyX includes automated backend and frontend checks enforced in GitHub Actions CI:

```bash
# Backend: unit/API tests & coverage
pytest tests/ -v
pytest --cov=core --cov=api tests/

# Backend: lint & format with Ruff
ruff check .
ruff format .

# Frontend: ESLint, Vitest & code-split Vite production build
npm --prefix frontend run lint
npm --prefix frontend run test:run
npm --prefix frontend run build
```

---

## 🔒 Security, Rate Limiting & Deployment

- **Vulnerability Disclosure & Privacy**: See [SECURITY.md](SECURITY.md) for responsible disclosure guidelines and our zero-disk media retention architecture.
- **Defense in Depth**: Integrated HTTP security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `X-XSS-Protection: 1; mode=block`, `Referrer-Policy: strict-origin-when-cross-origin`).
- **Rate Limiting**: Backed by SlowAPI to prevent denial-of-service abuse on compute-intensive ML endpoints.
- **Sandboxed Execution**: Sanitized file parsing routines protect against ZIP bomb attacks, malformed PDF scripts, and image decompression exploits.
- **Optimized Frontend Delivery**: Vite 6 vendor code-splitting separates React, Framer Motion, GSAP, Recharts, and icon bundles for fast initial page loads.
- **Production Deployment**: Compatible with Docker, Kubernetes, Hugging Face Spaces (Docker SDK), Vercel (frontend), and traditional cloud instances (AWS EC2, GCP Compute Engine, RunPod).

---

## 🤝 Contributing

Contributions are welcome! Please review [CONTRIBUTING.md](CONTRIBUTING.md) before opening a Pull Request, and use the issue templates under `.github/ISSUE_TEMPLATE/` for bug reports or feature proposals.

---

## 📄 License & Attribution
Mohamed Abrar S A

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

Created and maintained by the ProofyX Engineering Team. For licensing inquiries, commercial deployment, or enterprise partnerships, please open an issue or reach out through project support channels.
Mohamed Abrar
