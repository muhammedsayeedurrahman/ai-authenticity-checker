# Contributing to ProofyX

Thank you for your interest in contributing to **ProofyX**!

## Development Setup

1. Clone the repository and create a feature branch from `main`:
   ```bash
   git clone https://github.com/muhammedsayeedurrahman/ai-authenticity-checker.git
   cd ai-authenticity-checker
   git checkout -b feat/your-feature-name
   ```
2. Set up the Python environment (`Python 3.10–3.12`):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements-dev.txt
   ```
3. Install frontend dependencies (`Node.js 18+`):
   ```bash
   npm --prefix frontend install
   ```
4. Start both FastAPI (`:7861`) and Vite (`:5173`):
   ```bash
   python run_dev.py
   ```

## Before Opening a Pull Request

Run all local checks to ensure CI passes cleanly:

```bash
# Backend lint & tests
ruff check .
pytest tests/ -v

# Frontend lint, tests & production build
npm --prefix frontend run lint
npm --prefix frontend run test:run
npm --prefix frontend run build
```

## Pull Request Guidelines

- Keep PRs focused on a single feature, fix, or documentation update.
- Reference related issues using `Closes #<issue-number>` in the PR description.
- Never commit `.env` files, API keys, or model weights (`.pth`).
- Preserve honest reporting of measured benchmarks and never introduce unverified certification or accuracy claims.
