import pandas as pd
import numpy as np
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Download NLTK data
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')

def load_data(filepath):
    df = pd.read_csv(filepath, sep=";", header=None, names=['text', 'emotion'])
    return df

def preprocess_text(text):
    # Lowercase
    text = text.lower()
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove numbers
    text = ''.join([i for i in text if not i.isdigit()])
    
    # Remove URLs
    url_pattern = r'https?://\S+|www\.\S+'
    text = re.sub(url_pattern, '', text)
    
    # Remove HTML tags
    html_pattern = r'<.*?>'
    text = re.sub(html_pattern, '', text)
    
    # Remove emojis (simplified regex)
    # text = text.encode('ascii', 'ignore').decode('ascii') # Simple way to remove non-ascii
    # Or use the regex from notebook
    emoji_pattern = re.compile("["
        "\U0001F600-\U0001F64F"  # Emoticons
        "\U0001F300-\U0001F5FF"  # Symbols & pictographs
        "\U0001F680-\U0001F6FF"  # Transport & map symbols
        "\U0001F700-\U0001F77F"  # Alchemical symbols
        "\U0001F780-\U0001F7FF"
        "\U0001F800-\U0001F8FF"
        "\U0001F900-\U0001F9FF"  # Supplemental symbols
        "\U0001FA00-\U0001FA6F"
        "\U0001FA70-\U0001FAFF"
        "\U00002702-\U000027B0"  # Dingbats
        "\U000024C2-\U0001F251"
        "]+", flags=re.UNICODE)
    text = emoji_pattern.sub(r'', text)

    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    words = word_tokenize(text)
    cleaned = [i for i in words if i.lower() not in stop_words]
    return " ".join(cleaned)

def train():
    print("Loading data...")
    df = load_data("train.csv")
    
    print("Preprocessing text...")
    df['cleaned_text'] = df['text'].apply(preprocess_text)
    
    # Encode labels
    print("Encoding labels...")
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    df['emotion_label'] = le.fit_transform(df['emotion'])
    
    # Save the label encoder classes
    joblib.dump(le, 'label_encoder.pkl')
    print(f"Classes: {le.classes_}")
    
    X = df['cleaned_text']
    y = df['emotion_label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training model...")
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer()),
        ('svc', SVC(probability=True)) # probability=True for confidence scores
    ])
    
    pipeline.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = pipeline.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    
    print("Saving model...")
    joblib.dump(pipeline, 'emotion_model.pkl')
    print("Done!")

if __name__ == "__main__":
    train()
