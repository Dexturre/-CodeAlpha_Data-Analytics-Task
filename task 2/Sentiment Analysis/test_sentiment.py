#!/usr/bin/env python3
"""
Simple test script to demonstrate the sentiment analysis functionality
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from sentiment_analysis import SentimentAnalyzer

def test_sentiment_analysis():
    """Test the sentiment analysis with sample texts"""
    analyzer = SentimentAnalyzer()
    
    # Test texts with different sentiments
    test_texts = [
        "I absolutely love this product! It's amazing and works perfectly.",
        "This is the worst service I've ever experienced. Terrible!",
        "The weather is nice today, nothing special.",
        "Excellent quality and fast delivery. Highly recommended!",
        "Poor packaging and damaged product. Very disappointed.",
        "It's okay, does what it's supposed to do."
    ]
    
    print("Testing Sentiment Analysis:")
    print("=" * 50)
    
    for i, text in enumerate(test_texts, 1):
        result = analyzer.analyze_sentiment(text)
        print(f"{i}. Text: {text}")
        print(f"   Sentiment: {result['sentiment']} (Confidence: {result['confidence']:.2f})")
        print(f"   Compound Score: {result['compound']:.2f}")
        print()

if __name__ == "__main__":
    test_sentiment_analysis()
