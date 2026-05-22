from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)


def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    report = classification_report(y_test, predictions)

    matrix = confusion_matrix(y_test, predictions)

    probabilities = model.predict_proba(X_test)

    auc_score = roc_auc_score(
        y_test,
        probabilities,
        multi_class='ovo'
    )

    return report, matrix, auc_score