# ⚙️ Gear Safety Risk Prediction

**Physics-Informed Machine Learning for Gear Safety Classification**

A machine learning project that evaluates gear design safety using a physics-derived Safety Index and interpretable ML models. The project combines mathematical feature transformation, model evaluation, risk-sensitive threshold selection and interactive visualization to classify gear designs into **Safer** and **High Risk** categories.

---

## 1. Project Overview

The objective of this project is to classify gear designs according to their safety characteristics using the factors provided in the dataset.

Instead of treating the problem as a purely black-box classification task, the project explores the underlying mathematical relationship between the design parameters and the Safety Index. By transforming multiplicative relationships into logarithmic features, the model can learn the relationship more effectively while retaining interpretability.

The system provides:

- Safety Index calculation using the provided physics-based formula.
- Binary classification of gear designs.
- Comparison of multiple machine learning models.
- Logarithmic feature engineering.
- Risk-sensitive decision threshold selection.
- Physics-exponent verification.
- Interactive predictions and visualization through Streamlit.
- Batch analysis and error examination.

---

## 2. The Mathematical Insight

The problem contains a multiplicative relationship between the gear design parameters.

A multiplicative formula can be difficult for a linear model to learn directly. However, applying logarithms converts multiplication into addition and powers into coefficients.

For a general relationship:

**S = (Aᵃ × Bᵇ) / (Cᶜ × Dᵈ)**

Taking the natural logarithm (ln) of both sides gives:

**ln(S) = a·ln(A) + b·ln(B) − c·ln(C) − d·ln(D)**

This transformation converts the multiplicative relationship into an additive, linear form.

This allows Logistic Regression to learn the approximate exponents of the underlying physics-based relationship through the coefficients of the logarithmic features.

**The key idea:** use logarithmic features to make the mathematical structure of the problem easier for a linear classifier to learn.


## 3. Physics-Informed Feature Engineering

The project introduces a dedicated **physics-log feature set**, consisting of the logarithm of each factor involved in the Safety Index formula.

These features allow Logistic Regression to approximate the underlying mathematical relationship rather than relying only on the raw numerical inputs.

The learned coefficients can also be examined to assess whether the model recovers the expected mathematical exponents.

This makes the model more interpretable and connects machine learning results to the underlying engineering relationship.

---

## 4. Data & Label Analysis

The dataset contains 600 gear-design records divided into training and test datasets.

During analysis, the labels were compared against the Safety Index formula provided in the problem statement.

The recalculated formula disagreed with the supplied `high_risk` label in **33 out of 600 records (5.5%)**.

This suggests that the provided labels may contain inconsistencies. The disagreement rate provides an important context for interpreting the model's performance.

The formula-based disagreement analysis is treated as an error-analysis finding rather than proof that every mismatched label is incorrect.

---

## 5. Machine Learning Pipeline

The pipeline follows these major stages:

1. **Data Loading** – Read the supplied training and test Excel files.
2. **Data Analysis** – Examine feature distributions and label consistency.
3. **Feature Engineering** – Construct logarithmic features from the physics-related factors.
4. **Model Comparison** – Evaluate candidate classification models.
5. **Cross-Validation** – Compare models using repeated 5-fold cross-validation.
6. **Threshold Selection** – Select a decision threshold using out-of-fold training predictions and a risk-sensitive cost approach.
7. **Final Testing** – Evaluate the selected approach on the provided test dataset.
8. **Interpretability & Error Analysis** – Examine learned exponents and prediction disagreements.

---

## 6. Model Selection

Multiple classification approaches were evaluated.

The selected model was **Logistic Regression using physics-log features**, chosen based on cross-validation performance.

| Model / Feature Approach | Cross-Validation Performance |
|---|---|
| Logistic Regression – Raw Features | 90.3% |
| Logistic Regression – Log Features | 94.4% |
| Random Forest | ~86% |
| Gradient Boosting | ~86% |

The logarithmic transformation substantially improved Logistic Regression performance on this dataset.

---

## 7. Model Results

| Evaluation Metric | Result |
|---|---:|
| Selected Model | Logistic Regression – Physics-Log Features |
| 5-Fold CV Accuracy (3 Repeats) | 94.4% ± 1.6% |
| Selected Decision Threshold | 0.40 |
| Test Accuracy | 90.8% |
| Test Precision | 85.2% |
| Test Recall | 96.3% |
| Test F1-Score | 90.4% |
| Missed High-Risk Designs | 2 |
| False Alarms | 9 |

The decision threshold was selected using out-of-fold training predictions, with missed High-Risk designs assigned five times the cost of false alarms.

The resulting threshold reflects the project's risk-sensitive classification objective.

---

## 8. Physics Exponent Verification

One of the key interpretability tests was examining whether Logistic Regression on logarithmic features could approximately recover the exponents of the Safety Index relationship.

| Parameter | Expected Exponent | Learned Approximation |
|---|---:|---:|
| Module | 2 | ~1.9 |
| Torque | -1 | ~-1.0 |

The learned coefficients approximately align with the expected mathematical structure.

This provides an additional interpretability check alongside classification performance.

---

## 9. Label & Prediction Error Analysis

The out-of-fold prediction analysis identified 41 disagreements with the supplied labels:

- **29 disagreements** were associated with formula-label inconsistencies.
- **12 disagreements** were model errors, concentrated near the Safety Index boundary of 1.

The analysis highlights the importance of examining data quality, decision boundaries and label consistency instead of relying exclusively on accuracy.

---

## 10. Example Design Analysis

| Design | Safety Index | Classification |
|---|---:|---|
| Gear A | 4.94 | Safer |
| Gear B | 0.201 | High Risk |

For Gear B, the hand-calculated Safety Index and model prediction agree. The model estimates a High-Risk probability of approximately 0.997.

The application displays the hand calculation alongside the prediction to make the result easier to interpret.

---

## 11. Interactive Application

The Streamlit application provides an interactive environment for exploring gear safety predictions.

### Features

- Individual gear-design prediction.
- Hand-calculated Safety Index.
- Model probability visualization.
- Physics-exponent analysis.
- Design-rescue suggestions.
- Safe-region visualization.
- Batch design ranking.
- Prediction evidence and error review.

The application is designed to connect mathematical calculations, machine learning predictions and engineering interpretation through a visual interface.

---

## 12. Project Structure

```text
gear-safety/
│
├── app.py
├── requirements.txt
│
├── data/
│   ├── train.xlsx
│   └── test.xlsx
│
└── ml/
    ├── train_test.py
    └── outputs/
        ├── model files
        ├── result files
        └── analysis outputs
```

### Files

- `app.py` – Streamlit interface, visualization, prediction and interactive analysis.
- `ml/train_test.py` – Training, model comparison, evaluation, feature engineering and result generation.
- `requirements.txt` – Required Python libraries.
- `data/train.xlsx` – Training dataset.
- `data/test.xlsx` – Test dataset.
- `ml/outputs/` – Generated models and analytical outputs.

---

## 13. Installation & Execution

### Step 1: Clone or download the project

Place the project folder on your computer and open it in VS Code.

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Run the ML pipeline

```bash
python ml/train_test.py
```

This runs the training and evaluation pipeline and generates the model and result files required by the application.

### Step 4: Launch the Streamlit application

```bash
streamlit run app.py
```

If the model has not been generated yet, the application is configured to train automatically on its first launch.

---

## 14. Requirements

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Openpyxl

Install all dependencies using:

```bash
pip install -r requirements.txt
```

---

## 15. Limitations

- The dataset contains label inconsistencies that affect the achievable classification performance.
- The results are based on the supplied dataset and should not be interpreted as real-world gear certification.
- A classification model does not replace engineering validation, mechanical testing or professional safety assessment.
- The test results are specific to the supplied dataset and its distribution.
- The interactive application provides analytical support rather than a definitive engineering safety decision.

---

## 16. Conclusion

This project demonstrates how mathematical insight can improve machine learning performance and interpretability.

By transforming multiplicative engineering relationships into logarithmic features, Logistic Regression was able to learn the Safety Index structure more effectively than the tested alternative models.

The project combines physics-informed feature engineering, cross-validation, risk-sensitive threshold selection, exponent verification, error analysis and interactive visualization into a complete machine learning workflow.

**The central idea is not just predicting gear risk, but understanding why the model makes its prediction.**

---
