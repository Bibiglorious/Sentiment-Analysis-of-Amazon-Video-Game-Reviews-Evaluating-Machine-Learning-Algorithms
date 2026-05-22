import pandas as pd


def load_data():

    train_data = pd.read_csv(
        "data/raw/Amazon_video_games_reviews.txt",
        sep="\t",
        header=None
    )

    train_data.columns = [
        "Sentiment",
        "App_ID",
        "Review_Text"
    ]

    test_data = train_data.copy() 
    

    return train_data, test_data