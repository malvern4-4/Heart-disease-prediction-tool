# 🫀 Heart Disease Prediction

**Predict the presence of heart disease using classical machine learning — with rigorous feature selection and model comparison.**

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat-square&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?style=flat-square&logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## 📌 Overview

This project builds a binary classification pipeline to predict heart disease from 13 clinical features (based on the [UCI Cleveland Heart Disease dataset](https://archive.ics.uci.edu/ml/datasets/heart+disease)).

Three models are trained and compared:
- **Logistic Regression** — interpretable, fast baseline
- **SVM with RBF kernel** — non-linear decision boundary
- **SVM with Linear kernel** — linear SVM for comparison

Feature selection is performed using two complementary methods:
- **SelectKBest (chi²)** — statistical filter method
- **RFE (Recursive Feature Elimination)** — wrapper method with Logistic Regression

---

## 📊 Results

| Model | Accuracy | F1-Score | ROC-AUC | CV Accuracy |
|---|---|---|---|---|
| Logistic Regression | **98.4%** | **98.1%** | **1.000** | 94.6% ± 2.4% |
| SVM (Linear) | 96.7% | 96.3% | 0.999 | 93.8% ± 2.2% |
| SVM (RBF) | 95.1% | 94.1% | 0.997 | 89.2% ± 2.4% |

> **Best model:** Logistic Regression — highest ROC-AUC and F1

---

## 🗂️ Project Structure

```
heart-disease-prediction/
│
├── src/
│   └── model.py          # Full ML pipeline (EDA → Feature Selection → Train → Evaluate)
│
├── data/
│   └── heart.csv         # Drop the UCI dataset here (or use built-in simulation)
│
├── results/              # Auto-generated charts (gitignored by default)
│   ├── correlation_heatmap.png
│   ├── class_distribution.png
│   ├── roc_curves.png
│   ├── confusion_matrices.png
│   ├── model_comparison.png
│   └── feature_importance.png
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Usage

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/heart-disease-prediction.git
cd heart-disease-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Add the UCI dataset
#    Download from: https://archive.ics.uci.edu/ml/datasets/heart+disease
#    Place heart.csv in the data/ folder
#    Then update load_heart_data() in src/model.py to:
#    df = pd.read_csv("data/heart.csv")

# 4. Run the pipeline
python src/model.py
```

All charts are saved to the `results/` folder automatically.

---

## 🧪 Features Used

The 13 clinical features from the dataset:

| Feature | Description |
|---|---|
| `age` | Age in years |
| `sex` | Sex (1=male, 0=female) |
| `cp` | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure (mmHg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl |
| `restecg` | Resting ECG results |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of peak exercise ST segment |
| `ca` | Number of major vessels coloured |
| `thal` | Thalassemia type |

**Selected by feature selection (union of SKB + RFE):** `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `thalach`, `exang`, `oldpeak`, `ca`, `thal`

---

## 📈 Key Visualisations

| Chart | Description |
|---|---|
| Correlation Heatmap | Pairwise feature correlations |
| Class Distribution | Target class balance |
| ROC Curves | All 3 models overlaid |
| Confusion Matrices | Per-model prediction breakdown |
| Model Comparison | Accuracy / F1 / AUC bar chart |
| Feature Importance | SelectKBest vs RFE scores |

---

## 🛠️ Tech Stack

- Python 3.8+
- scikit-learn — models, feature selection, evaluation
- pandas / NumPy — data manipulation
- Matplotlib / Seaborn — visualisation

---

## 👤 Author

**Malvern Chikuhwa (Iccy)**
- 📌 CS Student | AI Data Annotator | English Tutor
- 🔗 [LinkedIn](https://www.linkedin.com/in/malvern-chikuhwa-6659a73b7)
- 💻 GitHub: [@YOUR_USERNAME](https://github.com/YOUR_USERNAME)

---

## 📜 License

MIT License — free to use, modify, and distribute with attribution.
