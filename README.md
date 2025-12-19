# Bank Transaction Fraud Detection - Machine Learning Project

## 📋 Project Overview

This project implements a machine learning-based fraud detection system for bank transactions. The goal is to identify fraudulent transactions using various machine learning algorithms, specifically Random Forest and Gradient Boosting classifiers. The project includes comprehensive data exploration, preprocessing, model training, and evaluation.

## 🎯 Objective

To develop and compare machine learning models that can accurately detect fraudulent bank transactions based on various transaction features such as amount, location, device type, account details, and customer demographics.

## 📊 Dataset

**Dataset Name:** `Bank_Transaction_Fraud_Detection.csv`

**Dataset Size:** 200,000 transactions

**Features:** 24 columns including:
- **Customer Information:** Customer_ID, Customer_Name, Age, Gender, State, City, Customer_Contact, Customer_Email
- **Account Details:** Account_Type, Account_Balance, Bank_Branch
- **Transaction Details:** Transaction_ID, Transaction_Date, Transaction_Time, Transaction_Amount, Transaction_Type, Transaction_Currency, Transaction_Description, Transaction_Device, Transaction_Location, Device_Type
- **Merchant Information:** Merchant_ID, Merchant_Category
- **Target Variable:** Is_Fraud (0 = Non-Fraud, 1 = Fraud)

**Fraud Rate:** Approximately 5.04% of transactions are fraudulent (imbalanced dataset)

## 🛠️ Requirements

### Python Libraries

```python
pandas          # Data manipulation and analysis
numpy           # Numerical computing
matplotlib      # Data visualization
seaborn         # Statistical data visualization
scikit-learn    # Machine learning algorithms and utilities
```

### Installation

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## 📁 Project Structure

```
├── Charan _ Thesis.ipynb          # Main Jupyter notebook
├── Bank_Transaction_Fraud_Detection.csv  # Dataset file
└── README.md                      # This file
```

## 🔍 Project Workflow

### 1. **Data Loading and Initial Exploration**

- Loads the dataset from CSV file
- Displays first 5 rows to understand data structure
- Shows data types of all columns
- Provides summary statistics for numerical and categorical columns
- Dataset contains 200,000 rows and 24 columns

### 2. **Data Cleaning**

- **Missing Values Check:** Verifies if there are any null values in the dataset
- **Duplicate Removal:** Identifies and removes duplicate rows
- Result: Clean dataset with no missing values or duplicates (200,000 rows maintained)

### 3. **Exploratory Data Analysis (EDA)**

The EDA section performs comprehensive analysis:

#### **Categorical Features Analysis**
- Visualizes distributions of categorical variables (top 10 categories)
- Includes: Gender, State, City, Bank_Branch, Account_Type, Transaction_Type, Merchant_Category, Transaction_Device, Transaction_Location, Device_Type, Transaction_Currency

#### **Numerical Features Analysis**
- Creates histograms for numerical features:
  - Age
  - Transaction_Amount
  - Account_Balance
  - Is_Fraud

#### **Fraud-Specific Analysis**
- **Fraud vs Non-Fraud Distribution:** Bar chart showing class imbalance
- **Fraud by Age:** Stacked histogram showing fraud distribution across age groups
- **Fraud by Transaction Amount:** Analysis of fraud patterns by transaction size
- **Fraud by Transaction Type:** Distribution of fraud across different transaction types
- **Fraud by Account Type:** Fraud patterns by account category
- **Fraud by Bank Branch:** Geographic analysis of fraud incidents

#### **Correlation Analysis**
- Generates correlation heatmap for numerical features to identify relationships

**Note:** EDA uses a 10% random sample of the data for faster visualization.

### 4. **Data Preprocessing**

#### **Feature Encoding**
- Uses Label Encoding to convert all categorical variables to numerical format
- Encodes all object-type columns using `LabelEncoder`

#### **Feature Selection**
- Drops irrelevant columns:
  - Customer_ID
  - Customer_Name
  - Transaction_ID
  - Merchant_ID
  - Customer_Contact
  - Customer_Email
  - Transaction_Description

#### **Feature Scaling**
- Applies `StandardScaler` to normalize numerical features:
  - Age
  - Transaction_Amount
  - Account_Balance

#### **Train-Test Split**
- Splits data into training (80%) and testing (20%) sets
- Uses stratified sampling to maintain fraud ratio in both sets
- Random state set to 42 for reproducibility
- Final training set: 160,000 samples with 16 features

### 5. **Model Training**

Two machine learning models are trained and compared:

#### **Model 1: Random Forest Classifier**
- **Handling Class Imbalance:** Uses `class_weight='balanced'` parameter to automatically adjust class weights inversely proportional to class frequencies
  - This technique gives more weight to the minority class (fraudulent transactions) during training
  - Automatically calculates weights as: `n_samples / (n_classes * np.bincount(y))`
  - Helps the model pay more attention to fraudulent transactions despite their low frequency (~5%)
- Hyperparameter tuning performed on:
  - `n_estimators`: [100, 200]
  - `max_depth`: [None, 10, 20]
  - `min_samples_split`: [2, 5]
- Best parameters selected based on test accuracy
- `class_weight='balanced'` is maintained throughout all hyperparameter combinations

#### **Model 2: Gradient Boosting Classifier**
- **Note:** Gradient Boosting Classifier does not support `class_weight` parameter directly
- Alternative approaches for handling imbalance would be needed (e.g., sample_weight parameter or resampling)
- Hyperparameter tuning performed on:
  - `n_estimators`: [100, 200]
  - `learning_rate`: [0.01, 0.1]
  - `max_depth`: [3, 5]

**Note:** Hyperparameter tuning uses a 10% sample of training data for faster computation.

### 6. **Model Evaluation**

#### **Model Comparison**
- Compares accuracy scores of both models using bar chart
- Selects the best performing model

#### **Best Model Evaluation**
- **Confusion Matrix:** Visual representation of true positives, true negatives, false positives, and false negatives
- **Classification Report:** Detailed metrics including:
  - Precision
  - Recall
  - F1-Score
  - Support (number of samples)
- **ROC Curve:** Receiver Operating Characteristic curve with AUC score
- **ROC-AUC Score:** Area under the ROC curve metric

## 📈 Results

### Model Performance Summary

- **Best Model:** Random Forest Classifier
- **Test Accuracy:** ~94.96%
- **ROC-AUC Score:** 0.5030


## 🔧 How to Run

1. **Install Dependencies**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```

2. **Prepare Dataset**
   - Ensure `Bank_Transaction_Fraud_Detection.csv` is in the same directory as the notebook
   - Or update the file path in Cell 1

3. **Run the Notebook**
   - Open `Charan _ Thesis.ipynb` in Jupyter Notebook or JupyterLab
   - Run all cells sequentially (Cell → Run All)
   - Or run cells individually to see step-by-step results

4. **View Results**
   - Visualizations will appear inline
   - Model performance metrics printed in output cells



## 👤 Author

Charan Sai Battula

## 📅 Project Date

Thesis Project - 19/12/2025
