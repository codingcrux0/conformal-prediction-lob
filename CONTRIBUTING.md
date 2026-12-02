# Contributing & Team Git Workflow

This guide explains how **Aditya**, **Sarvesh**, and **Rushank** work together on `conformal-prediction-lob` without overwriting each other's changes.

## Golden Rules
1. **Never push directly to `main`** once the team starts working in parallel—always work on a feature branch.
2. **Never commit `venv/`, `.env`, or large raw data files** (`data/raw/*`, `data/processed/*`). These are already excluded in `.gitignore`.
3. **Pull before you start coding** so your local branch has the latest updates.

---

## Daily Workflow (5 Commands)

### 1. Sync `main` first
```bash
git checkout main
git pull origin main
```

### 2. Create or switch to your own branch
```bash
git checkout -b feat/your-task-name
# Examples:
#   git checkout -b feat/data-pipeline
#   git checkout -b feat/forecaster-baselines
#   git checkout -b feat/monitors-conformal
```

### 3. Check what you changed and commit cleanly
```bash
git status
git add <files-you-edited>
git commit -m "Short summary of what changed"
```

### 4. Push your branch to GitHub
```bash
git push -u origin feat/your-task-name
```

### 5. Open a Pull Request (PR) on GitHub
Go to the repository on GitHub, click **Compare & pull request**, have a teammate review your diff, and merge into `main`.

---

## Setting Up Your Local Environment (First Time Only)
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
