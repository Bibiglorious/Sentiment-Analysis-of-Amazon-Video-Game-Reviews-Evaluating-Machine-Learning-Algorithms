from sklearn.feature_extraction.text import TfidfVectorizer

def vectorize_text(train_text, test_text):

    vectorizer = TfidfVectorizer()

    X_train = vectorizer.fit_transform(train_text)

    X_test = vectorizer.transform(test_text)

    return X_train, X_test, vectorizer


def analyze_companies(
    test_data,
    vectorizer,
    best_model
):

    aad_app_mapping = {
        'AAD_1': [
            'B004NWLM8K',
            'B004Q1NH4U',
            'B004LPBTAA'
        ],

        'AAD_2': [
            'B0046NNAOU',
            'B004R6HTWU',
            'B004N8KDNY'
        ],

        'AAD_3': [
            'B004KA0RBS',
            'B004NPELDA',
            'B004L26XXQ'
        ]
    }

    test_data_grouped = test_data.groupby('App_ID')

    app_scores = {}

    for app_id, app_data in test_data_grouped:

        app_reviews = app_data['Preprocessed_Text']

        app_reviews_vectorized = vectorizer.transform(
            app_reviews
        )

        predictions = best_model.predict(
            app_reviews_vectorized
        )

        sentiment_score = sum(
            predictions == 'positive'
        ) / len(predictions)

        app_scores[app_id] = sentiment_score

    aad_scores = {}

    for company, apps in aad_app_mapping.items():

        company_scores = []

        for app_id in apps:

            if app_id in app_scores:
                company_scores.append(app_scores[app_id])

        aad_scores[company] = (
            sum(company_scores) / len(company_scores)
        )

    best_company = max(
        aad_scores,
        key=aad_scores.get
    )

    print(
        f"Best company: {best_company}"
    )