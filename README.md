# Quora Question Pair Similarity Detection

## Overview

This project aims to identify whether two questions on Quora are semantically equivalent (duplicates) or not. Duplicate questions often clutter discussion forums and make it difficult for users to find the most relevant answers.

Using Natural Language Processing (NLP), feature engineering, and machine learning techniques, this project predicts whether a pair of questions expresses the same intent.

---

## Problem Statement

Quora receives millions of questions from users worldwide. Many questions are asked repeatedly using different wording.

For example:

**Question 1:** How can I learn Python quickly?
**Question 2:** What is the fastest way to learn Python?

Although the wording differs, both questions have the same intent.

The objective is to build a machine learning model capable of automatically identifying such duplicate question pairs.

---

## Dataset

**Source:** Quora Question Pairs Dataset (Kaggle)

### Dataset Features

| Column       | Description                                        |
| ------------ | -------------------------------------------------- |
| id           | Unique identifier                                  |
| qid1         | Question 1 ID                                      |
| qid2         | Question 2 ID                                      |
| question1    | First question                                     |
| question2    | Second question                                    |
| is_duplicate | Target variable (1 = Duplicate, 0 = Non-Duplicate) |

---

## Project Workflow

### 1. Exploratory Data Analysis (EDA)

Performed extensive analysis on:

* Missing values
* Duplicate records
* Class distribution
* Repeated questions
* Question frequency distribution
* Duplicate vs Non-Duplicate ratio

Key insights:

* Dataset contains both duplicate and non-duplicate question pairs.
* Several questions appear multiple times in the dataset.
* Class imbalance exists between duplicate and non-duplicate pairs.

---

### 2. Text Preprocessing

Applied multiple preprocessing techniques:

* Lowercase conversion
* HTML tag removal
* Special character normalization
* Currency symbol replacement
* Contraction handling
* Whitespace cleanup
* Text standardization

Example:

Before:

```text
I've already! wasn't <b>done</b>?
```

After:

```text
i have already was not done
```

---

### 3. Feature Engineering

#### Basic Features

Extracted handcrafted features such as:

* Question length
* Number of words
* Common word count
* Total word count
* Word share ratio

Features:

* q1_len
* q2_len
* q1_num_words
* q2_num_words
* word_common
* word_total
* word_share

---

### 4. Advanced NLP Features

#### Token-Based Features

Generated features based on:

* Common non-stopwords
* Common stopwords
* Common tokens
* First word similarity
* Last word similarity

Features:

* cwc_min
* cwc_max
* csc_min
* csc_max
* ctc_min
* ctc_max
* first_word_eq
* last_word_eq

---

#### Length-Based Features

* Absolute length difference
* Mean question length
* Longest common substring ratio

---

#### Fuzzy Matching Features

Using FuzzyWuzzy:

* QRatio
* Partial Ratio
* Token Sort Ratio
* Token Set Ratio

These features help capture semantic similarity even when wording differs.

---

### 5. Bag of Words (BoW)

Used CountVectorizer to convert textual data into numerical vectors.

Configuration:

```python
CountVectorizer(max_features=3000)
```

Both questions are vectorized and concatenated with engineered features to form the final feature set.

---

## Machine Learning Models

### Random Forest Classifier

Used as a baseline model for duplicate question classification.

Advantages:

* Handles high-dimensional features
* Robust to noise
* Easy to interpret

---

### XGBoost Classifier

Implemented gradient boosting for improved predictive performance.

Advantages:

* Better generalization
* Handles sparse features effectively
* Often outperforms traditional ensemble models

---

## Project Structure

```text
quora-question-pairs/
│
├── initial_EDA.ipynb
├── only-bow.ipynb
├── bow-with-basic-features.ipynb
├── bow-with-preprocessing-and-advanced-features.ipynb
│
├── streamlit-app/
│   ├── app.py
│   ├── helper.py
│   ├── requirements.txt
│   ├── Procfile
│   ├── setup.sh
│   └── readme.txt
│
└── README.md
```

---

## Streamlit Application

A Streamlit-based web application is included to test duplicate question detection in real time.

### Features

* User-friendly interface
* Real-time prediction
* Automated preprocessing
* Feature extraction pipeline
* Duplicate probability prediction

### Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* XGBoost
* NLTK
* BeautifulSoup
* FuzzyWuzzy
* Distance
* Matplotlib
* Seaborn
* Streamlit

---

## Future Improvements

* TF-IDF Vectorization
* Word2Vec Embeddings
* GloVe Embeddings
* BERT/Sentence-BERT
* Siamese Neural Networks
* Transformer-based architectures
* Hyperparameter optimization

---

## Results

The project demonstrates that combining:

* Text preprocessing
* Feature engineering
* Bag-of-Words representations
* Machine learning models

significantly improves duplicate question detection compared to using raw text alone.



