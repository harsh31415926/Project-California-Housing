# 🏠 Housing Price Prediction Pipeline

A complete **end-to-end machine learning pipeline** for predicting housing prices using the California housing dataset.  
This project demonstrates **data preprocessing, model training, and inference automation** using Scikit-learn.

---

## 🚀 Features

- 📊 Data preprocessing using pipelines (imputation + scaling + encoding)
- 🔀 Stratified sampling for balanced train-test split
- 🌲 Random Forest model for regression
- 💾 Model & pipeline persistence using Joblib
- 🔁 Automatic switch between **training and inference mode**
- 📁 Clean input/output CSV-based workflow

---

## 🧠 Tech Stack

- Python  
- Pandas, NumPy  
- Scikit-learn  
- Joblib  

---

## ⚙️ How It Works

### 🏗️ Training Phase
- Loads dataset (`housing_dataset.csv`)
- Performs **stratified split** based on income category
- Builds preprocessing pipeline:
  - Missing value imputation (median)
  - Feature scaling (StandardScaler)
  - One-hot encoding (categorical)
- Trains a **Random Forest Regressor**
- Saves:
  - `model.pkl`
  - `pipeline.pkl`
- Generates test input file (`input_data.csv`)

---

### 🔮 Inference Phase
- Loads saved model & pipeline
- Reads input data (`input_data.csv`)
- Validates column consistency
- Generates predictions
- Outputs results to `output_data.csv`

---

## 📂 Project Structure

---

## ▶️ Usage

### 1. Install dependencies

```bash```
pip install -r requirements.txt

### 2. Run the script
python main.py
