# Comparative Machine Learning Evaluation for Phishing Email Detection

A leakage-controlled and group-aware machine learning project comparing **Random Forest, XGBoost and Linear Support Vector Machine (SVM)** for binary phishing email detection using TF-IDF text features.

## Project Overview

This project develops and evaluates a reproducible phishing email detection pipeline. It combines email data from six sources, removes duplicates, audits potential data leakage, creates group-aware train and test partitions, extracts TF-IDF features and compares three machine learning algorithms under consistent experimental conditions.

## Dataset and Experimental Design

| Item | Value |
|---|---:|
| Initial email records | 82,486 |
| Records retained | 81,888 |
| Exact duplicates removed | 598 |
| Identified email groups | 72,998 |
| Locked test records | 16,633 |
| TF-IDF features | 5,000 |

Group-aware splitting is used to prevent duplicate or closely related emails from appearing across training and testing partitions.

## Models Evaluated

- Random Forest
- XGBoost
- Linear Support Vector Machine (SVM)

The models are evaluated using consistent data partitions, features and performance measures to support a fair comparison.

## Repository Structure

| Folder | Contents |
|---|---|
| `02_NOTEBOOKS` | Numbered notebooks and supporting analysis scripts |
| `03_RESULTS` | Evaluation tables, metrics, predictions and visual outputs |
| `05_REPORT_EVIDENCE` | Evidence prepared for the academic report |
| `09_ALIGNED_TECHNICAL_TRANSPARENCY_PACKAGE` | Auditing, methodology and reproducibility evidence |

## Reproducing the Analysis

1. Clone or download this repository.
2. Install Python and Jupyter Notebook.
3. Install the main dependencies:

```bash
    pip install pandas numpy scipy scikit-learn xgboost matplotlib seaborn jupyter

4. Open the notebooks inside `02_NOTEBOOKS`.
5. Run the numbered notebooks in their intended sequence.

Large reconstructed datasets and raw email files are intentionally excluded from GitHub because of file-size, licensing and responsible data-management requirements.

## Responsible Use

This repository was created for academic research and comparative evaluation. The models should not be treated as production-ready cybersecurity systems without additional validation, monitoring and human oversight.

## Author

**ANJUM11-SYS**

Academic machine learning research project for phishing email detection.
pip install pandas numpy scipy scikit-learn xgboost matplotlib seaborn jupyter
