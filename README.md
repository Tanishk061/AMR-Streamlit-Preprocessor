# AMR BioPrep + ML Studio

## Windows PowerShell setup
Open PowerShell in this folder, then run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Open the local URL shown in the terminal (normally http://localhost:8501).

## Workflows
1. Sequence preprocessing: upload FASTA/CSV/Excel or paste sequences.
2. Inspect accepted and rejected records, QC distributions, and feature matrix.
3. Analyze feature file: upload the exported feature matrix.
4. Read the feature guide, explore patterns, and train a supervised model only if you have a verified phenotype label.
5. Upload a compatible new feature matrix to obtain model predictions.

## Scientific requirements
Supervised AMR prediction requires measured labels (AST S/I/R or MIC) linked to each isolate. Train one antibiotic target at a time. Exclude IDs, raw sequence strings, duplicate isolates, and post-outcome metadata from predictors. Prefer isolate-, patient-, or study-level splits and independent external validation. Predictions are research estimates, not AST results or clinical recommendations.

This app extracts composition and k-mer features. It does not perform alignment, AMR gene detection, mutation calling, or clinical susceptibility interpretation.
