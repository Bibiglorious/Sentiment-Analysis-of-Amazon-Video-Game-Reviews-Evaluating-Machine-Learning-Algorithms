#Import libraries for the preprocessing of the data
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


def preprocess_text(text):

    text = text.lower()

    text = re.sub(r"[^a-zA-Z\s]", "", text)

    tokens = word_tokenize(text)

    stop_words = set(stopwords.words("english"))

    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    stemmer = PorterStemmer()

    tokens = [
        stemmer.stem(word)
        for word in tokens
    ]

    preprocessed_text = " ".join(tokens)

    return preprocessed_text