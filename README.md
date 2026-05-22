# Amazon Video Game Review Sentiment Analysis

## Project Overview

This project performs sentiment analysis on Amazon video game reviews using Natural Language Processing (NLP) and Machine Learning techniques.

The objective was to classify customer reviews into:
- Positive
- Neutral
- Negative

The project also evaluated the performance of machine learning algorithms and identified the best-performing model for sentiment classification.

## Dataset

The dataset consists of Amazon video game customer reviews containing:
- Sentiment labels
- Application/Product IDs
- Review text

Dataset size:
- 20,000 training reviews
- 20,000 testing reviews

## Technologies Used

- Python
- Pandas
- NumPy
- NLTK
- Scikit-learn
- Matplotlib
- TF-IDF Vectorization

## Machine Learning Models

The following machine learning models were implemented:

- k-Nearest Neighbors (kNN)
- Support Vector Machine (SVM)

## NLP Preprocessing

Text preprocessing included:
- Lowercasing
- Removing special characters
- Tokenization
- Stopword removal
- Stemming
- TF-IDF vectorization

## Evaluation Metrics

Models were evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- AUC-ROC Curve

## Results

The Support Vector Machine (SVM) model outperformed the KNN classifier across most evaluation metrics and was selected as the best-performing sentiment classification model.