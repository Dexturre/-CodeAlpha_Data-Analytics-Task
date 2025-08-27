import pandas as pd
import requests
from bs4 import BeautifulSoup
import json
import time
import random

class DataCollector:
    def __init__(self):
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
    
    def load_sample_data(self, source_type):
        """Load sample data from CSV files"""
        try:
            if source_type == 'amazon':
                return pd.read_csv('data/amazon_reviews.csv')
            elif source_type == 'social_media':
                return pd.read_csv('data/social_media_data.csv')
            elif source_type == 'news':
                return pd.read_csv('data/news_data.csv')
            else:
                raise ValueError("Invalid source type. Choose from: 'amazon', 'social_media', 'news'")
        except FileNotFoundError:
            print(f"Sample data file for {source_type} not found.")
            return pd.DataFrame()
    
    def scrape_amazon_reviews(self, product_url, max_reviews=10):
        """Scrape Amazon reviews (placeholder - in real scenario, use Amazon API)"""
        print("Amazon scraping would require proper API access or web scraping with proper permissions")
        return self.load_sample_data('amazon')
    
    def collect_twitter_data(self, hashtag, max_tweets=10):
        """Collect Twitter data (placeholder - requires Twitter API access)"""
        print("Twitter data collection requires API access")
        return self.load_sample_data('social_media')
    
    def scrape_news_articles(self, news_source, max_articles=10):
        """Scrape news articles (placeholder - requires proper web scraping setup)"""
        print("News scraping requires proper web scraping setup with respect to robots.txt")
        return self.load_sample_data('news')
    
    def generate_sample_data(self, source_type, num_samples=20):
        """Generate additional sample data for testing"""
        if source_type == 'amazon':
            reviews = [
                "Excellent product, highly recommended!",
                "Poor quality, very disappointed",
                "Average product, does the job",
                "Amazing value for money",
                "Terrible customer service",
                "Best purchase ever!",
                "Not worth the price",
                "Good but could be better",
                "Absolutely love it!",
                "Waste of money",
                "Perfect for my needs",
                "Disappointing performance",
                "Great features and quality",
                "Broken on arrival",
                "Satisfied with the purchase",
                "Would not buy again",
                "Exceeded my expectations",
                "Poor packaging",
                "Fast shipping, good product",
                "Not as described"
            ]
            return pd.DataFrame({
                'review_text': reviews,
                'rating': [random.randint(1, 5) for _ in range(num_samples)]
            })
        
        elif source_type == 'social_media':
            posts = [
                "Having a great day! 😊",
                "Traffic is awful today 😠",
                "Just finished my workout 💪",
                "Missing my flight, so frustrated",
                "Best concert ever! 🎵",
                "Phone battery died at worst time",
                "Loving this new restaurant!",
                "Rain ruined my plans ☔",
                "Promotion at work! 🎉",
                "Car broke down again",
                "Beautiful sunset today 🌅",
                "Lost my wallet 😢",
                "Amazing vacation! 🌴",
                "Internet down all day",
                "New puppy! So excited 🐶",
                "Failed my exam",
                "Got the job! 🎓",
                "Flight cancelled 😤",
                "Weekend getaway! 🏖️",
                "Sick and tired of this"
            ]
            return pd.DataFrame({
                'post_text': posts,
                'likes': [random.randint(0, 1000) for _ in range(num_samples)]
            })
        
        elif source_type == 'news':
            headlines = [
                "Economic Growth Exceeds Expectations",
                "Company Announces Major Layoffs",
                "New Policy Implemented Nationwide",
                "Scientific Breakthrough Achieved",
                "Natural Disaster Strikes Region",
                "Stock Market Shows Strong Performance",
                "Environmental Concerns Rise",
                "Technology Innovation Announced",
                "Political Tensions Increase",
                "Healthcare Improvements Reported",
                "Education Reforms Proposed",
                "Infrastructure Projects Delayed",
                "Cultural Event Successfully Concluded",
                "Security Breach Discovered",
                "Sports Team Wins Championship",
                "Economic Downturn Predicted",
                "New Regulations Enforced",
                "Community Service Initiative Launched",
                "Transportation Issues Reported",
                "Arts and Culture Festival Announced"
            ]
            return pd.DataFrame({
                'headline': headlines,
                'content': [f"Detailed content about {headline}" for headline in headlines],
                'date': pd.date_range('2024-01-01', periods=num_samples)
            })
    
    def save_data(self, df, filename, file_type='csv'):
        """Save collected data to file"""
        if file_type == 'csv':
            df.to_csv(f'../data/{filename}.csv', index=False)
        elif file_type == 'json':
            df.to_json(f'../data/{filename}.json', orient='records')
        print(f"Data saved to ../data/{filename}.{file_type}")
    
    def load_custom_data(self, file_path, file_type='csv'):
        """Load custom data from file"""
        try:
            if file_type == 'csv':
                return pd.read_csv(file_path)
            elif file_type == 'json':
                return pd.read_json(file_path, orient='records')
            else:
                raise ValueError("Unsupported file type")
        except FileNotFoundError:
            print(f"File {file_path} not found.")
            return pd.DataFrame()

    # Example usage
if __name__ == "__main__":
    collector = DataCollector()
    
    # Load sample data
    amazon_data = collector.load_sample_data('amazon')
    if amazon_data is not None and not amazon_data.empty:
        print("Amazon data loaded:", len(amazon_data), "records")
    else:
        print("No Amazon data loaded")
    
    # Generate additional sample data
    social_data = collector.generate_sample_data('social_media')
    if social_data is not None and not social_data.empty:
        print("Social media data generated:", len(social_data), "records")
    else:
        print("No social media data generated")
