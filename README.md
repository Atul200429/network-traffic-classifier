# 🛡️ Network Traffic Analysis and Classification System

A machine-learning system that analyses network-flow records and classifies them as **NORMAL** or **SUSPICIOUS**, with a Streamlit web app for live predictions and model-performance reporting.

> B.Tech CSE project, College of Smart Computing, COER University, Roorkee (September 2026)

**Live demo**
- 🌐 Web app (React): https://flow-sentinel-studio.lovable.app/
- 📊 Streamlit app: https://network-traffic-classifier-ffismxpbglsx8zqkseylpd.streamlit.app/
- ⚙️ API docs (FastAPI): https://network-traffic-classifier-8uoe.onrender.com/docs

> The API runs on a free tier and sleeps after inactivity, so the first request can take up to a minute.

---

## 1. Project Overview

Network traffic is too large and complex to inspect manually, and signature-based tools can miss patterns they have not seen before. This project trains classical machine-learning models on labelled network-flow data and wraps the best one in a web app where users can upload flow records (CSV) or enter a single flow manually and see whether it looks normal or suspicious.

The project is intended as a transparent, reproducible academic prototype, not a replacement for a production IDS/IPS.

## 2. Problem Statement

- Very large volumes of network traffic make manual monitoring slow and error-prone.
- Rule-based methods depend on predefined attack patterns and may miss new or modified threats.
- Many traffic features must be analysed together to spot unusual behaviour.

**Goal:** automatically classify each network flow as `NORMAL` or `SUSPICIOUS` and report model performance honestly, with particular attention to false negatives (missed attacks).

## 3. Dataset: CIC-IDS2017

- Source: Canadian Institute for Cybersecurity, <https://www.unb.ca/cic/datasets/ids-2017.html>
- Used the `MachineLearningCSV` version: 8 CSV files (Monday–Friday) with labelled flows and 78 numeric features.
- Binary mapping: `BENIGN → NORMAL`, every attack type → `SUSPICIOUS`. The original attack label is kept in a separate column for future multi-class work.

| Stage | Rows |
|---|---|
| Merged raw data | 2,830,743 |
| Removed (NaN / infinite values) | 2,867 |
| Removed (exact duplicates) | 307,078 |
| **Final clean dataset** | **2,520,798** |

| Class | Rows |
|---|---|
| NORMAL | 2,095,057 (~83%) |
| SUSPICIOUS | 425,741 (~17%) |

Attack types present: DoS Hulk, DDoS, PortScan, DoS GoldenEye, FTP-Patator, DoS slowloris, DoS Slowhttptest, SSH-Patator, Bot, Web Attack (Brute Force, XSS, SQL Injection), Infiltration, Heartbleed.

## 4. Technologies Used

- **Language:** Python 3
- **Data / ML:** pandas, NumPy, scikit-learn, joblib
- **Visualisation:** Matplotlib, Seaborn
- **App:** Streamlit
- **Training environment:** Google Colab
- **Version control:** Git & GitHub

## 5. Methodology

1. **Cleaning:** strip column names, remove infinite/NaN values and duplicates, drop constant columns.
2. **Leakage control:** `Destination Port` removed (dataset-specific shortcut); train/test split done **before** feature selection and scaling; scalers fitted on training data only.
3. **Split:** 80% train / 20% test, stratified (train: 2,016,638 rows, test: 504,160 rows).
4. **Feature selection:** removed 24 highly correlated features (|r| > 0.95), then kept the **top 20** by Random Forest importance.
5. **Training:** four models with class-weight balancing to handle the 83/17 imbalance.
6. **Evaluation:** accuracy, precision, recall, F1-score, confusion matrix, per-attack detection rate.

## 6. Machine Learning Models

| Model | Role |
|---|---|
| Logistic Regression | Simple linear baseline |
| Decision Tree | Interpretable non-linear model |
| Random Forest | Ensemble baseline with feature importance |
| SVM (RBF kernel) | Margin-based comparison (trained on a 30k stratified sample for speed) |

## 7. Model Performance and Comparison

Positive class = `SUSPICIOUS`. Evaluated on the held-out test set.

| Model | Accuracy | Precision | Recall | F1-score | Train time (s) |
|---|---|---|---|---|---|
| Logistic Regression | 0.9502 | 0.8146 | 0.9130 | 0.8610 | 21.7 |
| **Decision Tree** | **0.9976** | **0.9869** | **0.9994** | **0.9931** | 55.8 |
| Random Forest | 0.9972 | 0.9851 | 0.9988 | 0.9919 | 468.0 |
| SVM (RBF) | 0.9573 | 0.8463 | 0.9129 | 0.8784 | 9.8 |

**Selected model: Decision Tree.** It has the best F1 and recall, trains quickly, is interpretable, and the saved model is only ~0.1 MB, which makes deployment easy. Random Forest is almost identical in quality but much slower and larger.

Recall matters most here because a false negative means suspicious traffic was classified as normal. The Decision Tree missed only 54 of 85,148 suspicious flows in the test set.

### Detection rate per attack type (Decision Tree)

| Attack type | Detection rate | Test samples |
|---|---|---|
| Heartbleed | 1.0000 | 3 |
| FTP-Patator | 1.0000 | 1,129 |
| PortScan | 1.0000 | 18,186 |
| DoS Hulk | 0.9998 | 34,681 |
| DDoS | 0.9998 | 25,632 |
| DoS Slowhttptest | 0.9990 | 986 |
| DoS slowloris | 0.9982 | 1,101 |
| SSH-Patator | 0.9969 | 635 |
| DoS GoldenEye | 0.9939 | 1,968 |
| Web Attack – Brute Force | 0.9936 | 313 |
| Bot | 0.9635 | 384 |
| Web Attack – XSS | 0.9580 | 119 |
| Web Attack – SQL Injection | 0.8000 | 5 |
| Infiltration | 0.5000 | 6 |

Rates for Heartbleed, SQL Injection and Infiltration are based on very few test samples and should not be treated as reliable.

## 8. Confusion Matrices

![Confusion matrices](artifacts/confusion_matrices.png)

## 9. Feature Importance

![Top feature importances](artifacts/feature_importance.png)

Packet-length statistics (variance, mean, max/min of forward and backward packets), initial TCP window sizes and inter-arrival times are the most informative features.

## 10. Project Structure

```
network-traffic-classifier/
├── app.py                  # Streamlit web app
├── api.py                  # FastAPI backend (/predict, /predict-csv, /metrics ...)
├── requirements-api.txt    # Dependencies for the API (pinned for Render)
├── requirements.txt        # Python dependencies
├── README.md
├── notebooks/
│   └── training.ipynb      # Colab notebook: cleaning, training, evaluation
└── artifacts/
    ├── best_model.joblib           # trained Decision Tree
    ├── model_meta.json             # feature list, stats, metrics
    ├── model_comparison.csv
    ├── per_attack_detection.csv
    ├── confusion_matrices.png
    ├── feature_importance.png
    └── sample_traffic.csv          # demo flows to try in the app
```

## 11. How to Run the Project

```bash
# 1. Clone the repository
git clone https://github.com/Atul200429/network-traffic-classifier.git
cd network-traffic-classifier

# 2. Install dependencies (scikit-learn is pinned to the version used for training)
pip install -r requirements.txt

# 3. Start the app
streamlit run app.py

# Run the API locally
pip install -r requirements-api.txt
uvicorn api:app --reload
# then open http://127.0.0.1:8000/docs
```

Open the local URL shown in the terminal. In the app you can:

- **Upload CSV:** classify many flows at once and download the results (use `artifacts/sample_traffic.csv` to try it).
- **Manual entry:** load a normal or suspicious example, edit feature values and classify a single flow.
- **Threshold slider:** lower the suspicious threshold to catch more attacks at the cost of more false alarms.
- **Model performance tab:** comparison table, confusion matrices, feature importance and per-attack detection rates.

## 12. Limitations

- CIC-IDS2017 is a laboratory capture; performance on other networks may be lower. Random train/test splits on this dataset are known to give optimistic scores because flows from the same attack sessions appear in both sets.
- Unknown (zero-day) attacks may not resemble the labelled examples.
- Flow-level features only: no payload inspection and no full incident context.
- A `SUSPICIOUS` prediction means the pattern resembles attack traffic seen in training. It is not proof of a real security incident.
- Very rare attack classes (Infiltration, Heartbleed, SQL Injection) have too few samples for reliable evaluation.

## 13. Future Scope

- Multi-class attack classification using the retained attack labels
- Real-time flow ingestion in an authorised lab environment
- Explainable-AI methods (e.g. SHAP) to justify each prediction
- Cross-dataset evaluation (NSL-KDD, UNSW-NB15)
- Integration with IDS/IPS or SIEM tooling

## 14. Team

- [Atul Krishna](https://github.com/Atul200429)
- [Pallav Pankaj](https://github.com/PallavPankaj)
- [Rachit Roshan](https://github.com/rachit-roshan)
- [Subham Kr. Sinha](https://github.com/Subham766)

**Supervisor:** Mr. Anant Koshal, Department of Computer Science & Engineering, COER University

## 15. Citation

> I. Sharafaldin, A. H. Lashkari and A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization," Proc. 4th Int. Conf. Information Systems Security and Privacy (ICISSP), 2018.
