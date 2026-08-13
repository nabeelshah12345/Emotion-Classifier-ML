# 🧠 Emotion Detection from Text using Machine Learning

## 📌 Project Overview

This project focuses on detecting the **emotion expressed in a given text** using Natural Language Processing (NLP) and Machine Learning classification techniques. The objective was to preprocess textual data, extract meaningful features using different vectorization techniques, and compare multiple Machine Learning models for emotion classification.

In addition to implementation, this project helped me strengthen my understanding of text preprocessing, tokenization, stopword removal, **Bag of Words (BoW), TF-IDF, text classification, model evaluation, and model saving using Joblib**.

---

## 🎯 Objectives

* Clean and preprocess textual data.
* Perform tokenization and stopword removal.
* Convert text into numerical features using **BoW and TF-IDF**.
* Train and compare multiple Machine Learning classification models.
* Evaluate model performance using different metrics.
* Select and save the best-performing model.

---

## 🛠️ Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Seaborn
* NLTK
* Scikit-learn
* Joblib

---

## 📊 Project Workflow

1. Data Loading
2. Exploratory Data Analysis (EDA)
3. Text Cleaning & Preprocessing
4. Tokenization & Stopword Removal
5. Feature Extraction using BoW & TF-IDF
6. Train-Test Split
7. Model Training
8. Model Comparison
9. Model Evaluation
10. Model Saving using Joblib

---

## 🤖 Machine Learning Models

* Multinomial Naive Bayes
* Logistic Regression
* Support Vector Classifier (SVC)

Both **BoW and TF-IDF** representations were tested with the selected classification models to compare their performance.

---

## 📈 Model Evaluation

The trained models were evaluated using:

* Accuracy Score
* Macro F1 Score
* Weighted F1 Score
* Precision
* Recall

**Logistic Regression with Bag of Words (BoW)** was selected as the final model based on its overall performance.

---

## 💾 Model Files

The final model and required components were saved using Joblib:

* `BOW_LogisticRegression.pkl`
* `bow_vectorizer.pkl`
* `label_mapping.pkl`

---

## 🚀 Live Demo

You can try the deployed application here:

👉 **Live Demo**     : https://emotion-classifier-by-nabeel.streamlit.app/

---

## 🤝 Feedback

Suggestions and feedback are always appreciated.

If you found this project helpful, feel free to ⭐ this repository.
