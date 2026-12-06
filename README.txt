# SpamSleuth – SMS Spam Classification

A machine learning project that classifies SMS messages as **Spam** or **Ham (Not Spam)** using Natural Language Processing (NLP) and supervised machine learning.

The project explores text preprocessing, exploratory data analysis, TF-IDF feature extraction, model comparison, and evaluation using metrics beyond accuracy. It also includes a Streamlit interface for testing SMS messages.

🚀 **Live Demo:** [Try SpamSleuth](https://anu-006-spamsleuth-app-ftwnla.streamlit.app/)

## Project Overview

Spam messages can contain unwanted advertisements, suspicious links, and potentially fraudulent offers. SpamSleuth aims to automatically identify such messages using machine learning.

The project uses the SMS Spam Collection dataset and compares multiple classification algorithms to identify a suitable model.

## Features

- Classify SMS messages as Spam or Ham.
- Text preprocessing using tokenization, stopword removal, punctuation removal, and stemming.
- Exploratory Data Analysis (EDA) to understand message patterns.
- Word clouds and frequent-word analysis for spam and ham messages.
- TF-IDF-based text feature extraction.
- Comparison of multiple machine learning classifiers.
- Model evaluation using accuracy, precision, recall, F1-score, confusion matrix, and ROC-AUC.
- Streamlit-based interface for interactive predictions.

## Dataset

**SMS Spam Collection Dataset**

Source: [UCI SMS Spam Collection Dataset – Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)

The dataset contains SMS messages labelled as:

- **Ham (0):** Legitimate messages.
- **Spam (1):** Unwanted or promotional messages.

After removing duplicates, the dataset contains 5,169 messages.

| Class | Number of messages |
|---|---:|
| Ham | 4,516 |
| Spam | 653 |
| Total | 5,169 |

The dataset is imbalanced, with significantly more ham messages than spam messages.

### Handling Class Imbalance

- Used `stratify=y` during the train-test split to preserve the original class proportions in both sets.
- Evaluated models using precision, recall, and F1-score in addition to accuracy.

Accuracy alone can be misleading for an imbalanced dataset because a model may perform well on the majority class while failing to identify enough spam messages.

## Project Workflow

1. **Data Cleaning:** Removed unnecessary columns and duplicate records.
2. **Exploratory Data Analysis:** Examined class distribution, message length, word count, and frequent terms.
3. **Text Preprocessing:**
   - Lowercase conversion
   - Tokenization
   - Removal of non-alphanumeric tokens
   - Stopword and punctuation removal
   - Porter stemming
4. **Feature Extraction:** Converted processed text into numerical features using TF-IDF with a maximum of 3,000 features.
5. **Model Comparison:** Evaluated five classification algorithms using 5-fold Stratified Cross-Validation on the training set.
6. **Model Selection:** Selected Bernoulli Naive Bayes based on the overall evaluation results.
7. **Final Evaluation:** Evaluated the selected model on the held-out test set.

## Machine Learning Models

The following classifiers were compared:

- Random Forest Classifier
- Multinomial Naive Bayes
- Bernoulli Naive Bayes
- Gaussian Naive Bayes
- Logistic Regression

### Cross-Validation Results

The following are the mean scores obtained from 5-fold Stratified Cross-Validation.

| Classifier | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Random Forest | 97.10% | 98.99% | 77.78% | 87.08% |
| Multinomial NB | 96.57% | 99.73% | 73.00% | 84.23% |
| Bernoulli NB | **97.27%** | 99.51% | **78.74%** | **87.90%** |
| Gaussian NB | 84.74% | 44.61% | 84.11% | 58.25% |
| Logistic Regression | 95.62% | 96.84% | 67.64% | 79.43% |

### Why Bernoulli Naive Bayes?

Bernoulli Naive Bayes achieved the highest cross-validation accuracy and F1-score among the evaluated models, along with high precision and competitive recall.

It provided a good balance between correctly identifying spam messages and avoiding false spam predictions.

## Final Model Evaluation

The selected Bernoulli Naive Bayes model was evaluated on the held-out test set.

| Metric | Result |
|---|---:|
| Accuracy | 98% |
| Spam Precision | 99% |
| Spam Recall | 85% |
| Spam F1-Score | 91% |
| ROC-AUC | 0.9950 |

The confusion matrix and classification report provide additional insight into the model's performance on both classes.

**Why these metrics matter:**

- **Accuracy:** Measures the overall proportion of correct predictions.
- **Precision:** Indicates how many messages predicted as spam were actually spam.
- **Recall:** Indicates how many actual spam messages were successfully identified.
- **F1-Score:** Balances precision and recall.
- **ROC-AUC:** Measures the model's ability to distinguish between the two classes across classification thresholds.

## Tech Stack

- **Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn, WordCloud
- **NLP:** NLTK
- **Machine Learning:** Scikit-learn
- **Feature Extraction:** TF-IDF
- **Interface:** Streamlit
- **Model Persistence:** Pickle
- **Development:** Jupyter Notebook / Google Colab

## Project Structure

```text
SpamSleuth/
│
├── models/
│   └── model.pkl
│
├── notebooks/
│   └── SMS_Spam_Classification.ipynb
│
├── app.py
├── style.css
├── requirements.txt
└── README.md
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/anu-006/SpamSleuth.git
cd SpamSleuth
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to interact with the application.

## Learning Outcomes

Through this project, I gained practical experience with:

- Cleaning and exploring an imbalanced text dataset.
- Building an NLP preprocessing pipeline.
- Converting text into numerical features using TF-IDF.
- Comparing different machine learning algorithms.
- Understanding why accuracy alone is insufficient for imbalanced classification.
- Applying stratified cross-validation.
- Evaluating classification models using multiple metrics.
- Saving trained machine learning pipelines for application use.


**SpamSleuth** – Exploring practical NLP and machine learning for SMS spam detection.