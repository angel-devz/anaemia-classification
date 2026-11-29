# Anemia Classification

A machine learning project that classifies whether a person is anemic based on blood test parameters.

## Overview

Anemia is a condition in which the blood lacks enough healthy red blood cells or hemoglobin. This project uses supervised machine learning to predict anemia from routine blood test values, helping show how ML can support early screening.

## Dataset

The model uses blood test features such as:

| Feature | Description |
|---|---|
| Gender | 0 = Male, 1 = Female |
| Hemoglobin | Hemoglobin level (g/dL) |
| MCH | Mean Corpuscular Hemoglobin (pg) |
| MCHC | Mean Corpuscular Hemoglobin Concentration (g/dL) |
| MCV | Mean Corpuscular Volume (fL) |
| Result | Target: 0 = Not Anemic, 1 = Anemic |

## Workflow

1. Data loading and cleaning
2. Exploratory data analysis (EDA) and visualization
3. Feature scaling and train/test split
4. Model training and comparison
5. Evaluation with accuracy, precision, recall, F1-score and confusion matrix

## Models

- Logistic Regression
- K-Nearest Neighbors
- Decision Tree
- Random Forest
- Support Vector Machine

## Tech Stack

- Python
- pandas, NumPy
- scikit-learn
- Matplotlib, Seaborn
- Jupyter Notebook

## Getting Started

```bash
git clone https://github.com/angel-devz/anemia-classification.git
cd anemia-classification
pip install -r requirements.txt
jupyter notebook
```

## Project Structure

```
anemia-classification/
├── data/              # Dataset
├── notebooks/         # Jupyter notebooks (EDA, training)
├── models/            # Saved models
├── requirements.txt
└── README.md
```

## Disclaimer

This project is for educational purposes only and is not a substitute for professional medical diagnosis.

## Author

**Angel Lakra**
B.Tech CSE (AI & ML), Galgotias University
GitHub: [@angel-devz](https://github.com/angel-devz)
