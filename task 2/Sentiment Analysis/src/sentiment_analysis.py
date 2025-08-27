import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import re

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')

class SentimentAnalyzer:
    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
    
    def preprocess_text(self, text):
        """Preprocess text by cleaning and normalizing"""
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens if token not in self.stop_words]
        
        return ' '.join(tokens)
    
    def analyze_vader(self, text):
        """Analyze sentiment using VADER"""
        scores = self.analyzer.polarity_scores(text)
        return scores
    
    def analyze_textblob(self, text):
        """Analyze sentiment using TextBlob"""
        blob = TextBlob(text)
        return blob.sentiment
    
    def get_sentiment_label(self, compound_score):
        """Convert compound score to sentiment label"""
        if compound_score >= 0.05:
            return 'positive'
        elif compound_score <= -0.05:
            return 'negative'
        else:
            return 'neutral'
    
    def analyze_sentiment(self, text):
        """Comprehensive sentiment analysis"""
        if not text or pd.isna(text):
            return {'sentiment': 'neutral', 'confidence': 0.0, 'compound': 0.0}
        
        # Preprocess text
        processed_text = self.preprocess_text(text)
        
        # Get VADER scores
        vader_scores = self.analyze_vader(text)
        
        # Get TextBlob scores
        blob_scores = self.analyze_textblob(text)
        
        # Combine results (weighted average)
        compound_score = (vader_scores['compound'] * 0.7 + blob_scores.polarity * 0.3)
        confidence = abs(compound_score)
        
        sentiment_label = self.get_sentiment_label(compound_score)
        
        return {
            'sentiment': sentiment_label,
            'confidence': confidence,
            'compound': compound_score,
            'vader_positive': vader_scores['pos'],
            'vader_negative': vader_scores['neg'],
            'vader_neutral': vader_scores['neu'],
            'textblob_polarity': blob_scores.polarity,
            'textblob_subjectivity': blob_scores.subjectivity
        }
    
    def analyze_dataset(self, df, text_column):
        """Analyze sentiment for an entire dataset"""
        results = []
        
        for _, row in df.iterrows():
            text = row[text_column]
            sentiment_result = self.analyze_sentiment(text)
            results.append(sentiment_result)
        
        return pd.DataFrame(results)
    
    def visualize_sentiment_distribution(self, sentiment_df, title="Sentiment Distribution"):
        """Create visualization of sentiment distribution"""
        plt.figure(figsize=(10, 6))
        
        # Count sentiment labels
        sentiment_counts = sentiment_df['sentiment'].value_counts()
        
        # Create pie chart
        plt.subplot(1, 2, 1)
        plt.pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%')
        plt.title(f'{title} - Pie Chart')
        
        # Create bar chart
        plt.subplot(1, 2, 2)
        sns.barplot(x=sentiment_counts.index, y=sentiment_counts.values)
        plt.title(f'{title} - Bar Chart')
        plt.xlabel('Sentiment')
        plt.ylabel('Count')
        
        plt.tight_layout()
        plt.show()
    
    def get_sentiment_trends(self, df, text_column, date_column=None):
        """Analyze sentiment trends over time if date column is available"""
        sentiment_results = self.analyze_dataset(df, text_column)
        result_df = df.copy()
        result_df = pd.concat([result_df, sentiment_results], axis=1)
        
        if date_column and date_column in df.columns:
            # Convert to datetime if not already
            result_df[date_column] = pd.to_datetime(result_df[date_column])
            
            # Group by date and calculate average sentiment
            trends = result_df.groupby(result_df[date_column].dt.date).agg({
                'compound': 'mean',
                'sentiment': lambda x: x.value_counts().index[0] if not x.empty else 'neutral'
            }).reset_index()
            
            return trends
        
        return result_df

# Example usage
if __name__ == "__main__":
    analyzer = SentimentAnalyzer()
    
    # Test with sample text
    sample_text = "I absolutely love this product! It's amazing and works perfectly."
    result = analyzer.analyze_sentiment(sample_text)
    print(f"Text: {sample_text}")
    print(f"Sentiment: {result['sentiment']}")
    print(f"Confidence: {result['confidence']:.2f}")
