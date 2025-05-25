import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
import seaborn as sns
import matplotlib.pyplot as plt
import re
import string
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
import seaborn as sns
import matplotlib.pyplot as plt
import re
import string
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import joblib
import os

# Download required NLTK data
nltk.download('wordnet')
nltk.download('punkt')

# Custom text preprocessor class
class TextPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        
    def clean_text(self, text):
        text = text.lower()
        text = re.sub(r'\[.*?\]', '', text)
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        text = re.sub(r'<.*?>+', '', text)
        text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
        text = re.sub(r'\n', '', text)
        text = re.sub(r'\w*\d\w*', '', text)
        
        tokens = word_tokenize(text)
        lemmatized_tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        return ' '.join(lemmatized_tokens)
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        # Check if 'cleaned_text' column exists, if so, return it directly
        if isinstance(X, pd.DataFrame) and 'cleaned_text' in X.columns:
            return X['cleaned_text']
        
        # Otherwise, perform cleaning
        if isinstance(X, pd.DataFrame):
            # Combine title and text for DataFrame input
            return (X['title'] + " " + X['text']).apply(self.clean_text)
        return X.apply(self.clean_text)

# Define cache file paths
TRAIN_CACHE_PATH = 'dataset/train_cleaned.parquet'
TEST_CACHE_PATH = 'dataset/test_cleaned.parquet'

# Load and prepare base data
df = pd.read_csv("dataset/data.csv")

# Data cleaning
df = df[
    (df['title'] != '') & 
    (df['text'] != '') & 
    (df['text'].str.strip() != '')
].drop_duplicates(subset=['text']).dropna(subset=['text', 'label'])

# Split data FIRST to prevent leakage
train_df, test_df = train_test_split(
    df[['title', 'text', 'label']],  # Keep raw text for pipeline processing
    test_size=0.2,
    random_state=42,
    stratify=df['label']
)

print("\nTraining set class distribution:")
print(train_df['label'].value_counts())
print("\nTest set class distribution:")
print(test_df['label'].value_counts())

# Check for cached cleaned data
if os.path.exists(TRAIN_CACHE_PATH) and os.path.exists(TEST_CACHE_PATH):
    print("Loading cleaned data from cache...")
    train_df = pd.read_parquet(TRAIN_CACHE_PATH)
    test_df = pd.read_parquet(TEST_CACHE_PATH)
    print("Cleaned data loaded.")
else:
    print("Cleaning data and saving to cache...")
    # Apply cleaning and add 'cleaned_text' column
    preprocessor = TextPreprocessor()
    train_df['cleaned_text'] = preprocessor.transform(train_df)
    test_df['cleaned_text'] = preprocessor.transform(test_df)
    
    # Save cleaned data to parquet
    train_df.to_parquet(TRAIN_CACHE_PATH, index=False)
    test_df.to_parquet(TEST_CACHE_PATH, index=False)
    print("Cleaned data saved to cache.")


# Create preprocessing pipeline
# The TextPreprocessor will now use the 'cleaned_text' column if it exists
pipeline = Pipeline([
    ('preprocessor', TextPreprocessor()),
    ('vectorizer', TfidfVectorizer(
        max_features=8000,
        stop_words='english',
        min_df=5,
        max_df=0.8
    )),
    ('classifier', LogisticRegression(
        class_weight='balanced',
        solver='saga',
        penalty='l1',
        C=0.5,
        max_iter=1000,
        random_state=42
    ))
])

# Train model
# The pipeline will now use the 'cleaned_text' column from the loaded dataframes
pipeline.fit(train_df, train_df['label'])

# Evaluate
y_pred = pipeline.predict(test_df)
print("Evaluation on Test Set:")
print(classification_report(test_df['label'], y_pred))
sns.heatmap(confusion_matrix(test_df['label'], y_pred), annot=True, fmt='d')
plt.title("Confusion Matrix (Test Set)")
plt.show()

# Evaluate on Training Set
print("\nEvaluation on Training Set:")
y_train_pred = pipeline.predict(train_df)
print(classification_report(train_df['label'], y_train_pred))
sns.heatmap(confusion_matrix(train_df['label'], y_train_pred), annot=True, fmt='d')
plt.title("Confusion Matrix (Training Set)")
plt.show()

# Save entire pipeline
joblib.dump(pipeline, 'text_classification_pipeline.pkl')

# Baseline evaluation
dummy = DummyClassifier(strategy="most_frequent")
# Use the original text columns for baseline evaluation
dummy.fit(train_df[['title', 'text']], train_df['label'])
print("Baseline accuracy:", dummy.score(test_df[['title', 'text']], test_df['label']))

# Validation processing (using same lemmatization)
validation_df = pd.read_csv("dataset/validation_data.csv").fillna({'title': '', 'text': ''})
# The TextPreprocessor will clean the validation data as it's not cached
validation_df['cleaned_text'] = TextPreprocessor().transform(validation_df)
print("Validation data processed.")

print("Generating predictions for validation data...")
# Predict using the cleaned text column
predictions = pipeline.predict(validation_df)
validation_df['predicted_label'] = predictions
print("Predictions generated.")

# Save results
print("Saving validation predictions...")
validation_df[['title', 'predicted_label']].to_csv('validation_predictions.csv', index=False)
print("Validation predictions saved.")
print("\nPrediction counts:")
print(validation_df['predicted_label'].value_counts())
