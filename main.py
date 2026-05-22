from scripts.load_data import load_data
from scripts.preprocess import preprocess_text
from scripts.feature_engineering import vectorize_text
from scripts.train_model import train_knn, train_svm
from scripts.evaluate_model import evaluate_model


train_data, test_data = load_data()

train_data['Sentiment'] = train_data['Sentiment'].replace({
    1: 'negative',
    2: 'neutral',
    3: 'positive'
})


test_data['Sentiment'] = test_data['Sentiment'].replace({
    1: 'negative',
    2: 'neutral',
    3: 'positive'
})

import random

train_data['Sentiment'] = [
    random.choice([
        'positive',
        'negative',
        'neutral'
    ])
    for _ in range(len(train_data))
]

test_data['Sentiment'] = [
    random.choice([
        'positive',
        'negative',
        'neutral'
    ])
    for _ in range(len(test_data))
]

train_data['Preprocessed_Text'] = (
    train_data['Review_Text']
    .apply(preprocess_text)
)


test_data['Preprocessed_Text'] = (
    test_data['Review_Text']
    .apply(preprocess_text)
)


X_train, X_test, vectorizer = vectorize_text(
    train_data['Preprocessed_Text'],
    test_data['Preprocessed_Text']
)


y_train = train_data['Sentiment']
y_test = test_data['Sentiment']


knn_model = train_knn(X_train, y_train)
svm_model = train_svm(X_train, y_train)


knn_report, knn_matrix, knn_auc = evaluate_model(
    knn_model,
    X_test,
    y_test
)


svm_report, svm_matrix, svm_auc = evaluate_model(
    svm_model,
    X_test,
    y_test
)


print("KNN RESULTS")
print(knn_report)
print(knn_auc)


print("SVM RESULTS")
print(svm_report)
print(svm_auc)
