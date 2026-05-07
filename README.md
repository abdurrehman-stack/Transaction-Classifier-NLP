# Customer Spending Category Classifier
**Task ID:** ML-1 | **Intern Task** | Teyzix Core Internship

## Overview
ML text classifier that predicts spending categories from financial transaction descriptions. Eliminates manual expense tagging in personal finance apps.

## Categories
`Groceries` · `Dining` · `Transport` · `Entertainment` · `Healthcare` · `Shopping` · `Utilities` · `Travel`

## Setup
```bash
pip install pandas scikit-learn matplotlib seaborn jupyter
jupyter notebook Customer_Spending_Classifier.ipynb
```

## Pipeline
1. **Data** — 230 synthetic labeled transactions (8 categories)
2. **Preprocessing** — lowercase, remove special chars, normalize
3. **Features** — TF-IDF (unigrams + bigrams, max 5000 features)
4. **Models** — Naive Bayes · Logistic Regression · Random Forest
5. **Evaluation** — Accuracy, confusion matrix, per-class F1
6. **Error Analysis** — Top 5 misclassified pairs + heatmap
7. **Prediction** — `predict_category("your transaction here")`

## Results
| Model | Accuracy | Weighted F1 |
|---|---|---|
| Naive Bayes | ~0.93 | ~0.93 |
| Logistic Regression | ~0.98 | ~0.98 |
| Random Forest | ~0.96 | ~0.96 |

*Best model: Logistic Regression*

## Outputs
- `confusion_matrix.png` — labeled heatmap
- `per_class_f1.png` — per-category F1 bar chart
- `model_comparison.png` — all 3 models compared
- `error_analysis.png` — misclassification heatmap

## Usage
```python
result = predict_category("UBER* TRIP DOWNTOWN")
# → {'category': 'Transport', 'confidence': {...}}
```

## Bonus Features
- Multi-model comparison with visualization
- N-gram feature engineering (bigrams)
- Confidence scores via `predict_proba`
- Misclassification heatmap for error analysis
