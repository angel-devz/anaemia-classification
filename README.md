# Anaemia Classification

A machine learning project that predicts whether a person is anaemic from Complete Blood Count (CBC) test values, with a Streamlit web app for instant predictions.

## Overview

Anaemia is a condition in which the blood lacks enough healthy red blood cells or hemoglobin. This project trains and compares several supervised ML models on blood test data, saves the best one, and serves it through a simple web interface.

## Dataset

`anaemia.csv` contains 1,421 records (Anaemia dataset from Kaggle) with these columns:

| Feature | Description |
|---|---|
| Gender | 0 = Male, 1 = Female |
| Hemoglobin | Hemoglobin level (g/dL) |
| MCH | Mean Corpuscular Hemoglobin (pg) |
| MCHC | Mean Corpuscular Hemoglobin Concentration (g/dL) |
| MCV | Mean Corpuscular Volume (fL) |
| Result | Target: 0 = Not Anaemic, 1 = Anaemic |

## Workflow

1. Setup: install libraries and download the dataset
2. Exploratory data analysis (plots saved as `plot_1.png` to `plot_4.png`)
3. Train and compare multiple ML models
4. Evaluate the best model and save it to `anaemia_model.pkl`
5. Serve predictions with a Streamlit app

## Models Compared

- Random Forest
- Gradient Boosting
- Logistic Regression
- Decision Tree
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)

The best-performing model and its test accuracy are shown at the top of the web app.

## Tech Stack

- Python
- pandas, NumPy
- scikit-learn
- Matplotlib, Seaborn
- joblib
- Streamlit

## Getting Started

### Option 1: Windows (one click)

Double-click `start.bat`. It installs the required packages and launches the app.

### Option 2: Manual

```bash
git clone https://github.com/angel-devz/anaemia-classification.git
cd anaemia-classification
pip install -r requirements.txt

# (optional) retrain the models
python train.py

# run the web app
streamlit run app.py
```

Then open the local URL shown in the terminal, enter the CBC values, and get the prediction.

## Project Structure

```
anaemia-classification/
├── anaemia.csv            # Dataset
├── anaemiaclfn.ipynb     # Jupyter notebook (EDA + training)
├── train.py              # Training script: EDA, model comparison, saves best model
├── anaemia_model.pkl     # Saved best model
├── app.py                # Streamlit web app
├── start.bat             # One-click setup and launch (Windows)
├── plot_1.png ... plot_4.png  # EDA plots
├── requirements.txt
└── README.md
```

## Disclaimer

This project is for educational purposes only and is not a substitute for professional medical diagnosis.

## Author

**Angel Lakra**  
B.Tech CSE (AI & ML), Galgotias University  
GitHub: [@angel-devz](https://github.com/angel-devz)
