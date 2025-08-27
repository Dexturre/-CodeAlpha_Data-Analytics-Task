import pandas as pd
import argparse
from sentiment_analysis import SentimentAnalyzer
from data_collection import DataCollector
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    parser = argparse.ArgumentParser(description='Sentiment Analysis Application')
    parser.add_argument('--source', type=str, choices=['amazon', 'social_media', 'news', 'all'], 
                       default='all', help='Data source to analyze')
    parser.add_argument('--generate', action='store_true', help='Generate sample data')
    parser.add_argument('--visualize', action='store_true', help='Show visualizations')
    parser.add_argument('--file', type=str, help='Custom file path for analysis')
    
    args = parser.parse_args()
    
    # Initialize components
    analyzer = SentimentAnalyzer()
    collector = DataCollector()
    
    print("=" * 60)
    print("SENTIMENT ANALYSIS APPLICATION")
    print("=" * 60)
    
    # Load or generate data
    datasets = {}
    
    if args.file:
        # Load custom file
        custom_data = collector.load_custom_data(args.file)
        if custom_data is not None and not custom_data.empty:
            datasets['custom'] = custom_data
            print(f"Loaded custom data: {len(custom_data)} records")
        else:
            print("Failed to load custom file")
            return
    
    if args.source in ['amazon', 'all'] and not args.file:
        amazon_data = collector.load_sample_data('amazon')
        if amazon_data is not None and not amazon_data.empty:
            datasets['amazon'] = amazon_data
            print(f"Amazon reviews loaded: {len(amazon_data)} records")
    
    if args.source in ['social_media', 'all'] and not args.file:
        social_data = collector.load_sample_data('social_media')
        if social_data is not None and not social_data.empty:
            datasets['social_media'] = social_data
            print(f"Social media data loaded: {len(social_data)} records")
    
    if args.source in ['news', 'all'] and not args.file:
        news_data = collector.load_sample_data('news')
        if news_data is not None and not news_data.empty:
            datasets['news'] = news_data
            print(f"News data loaded: {len(news_data)} records")
    
    if args.generate:
        print("\nGenerating additional sample data...")
        if args.source in ['amazon', 'all']:
            amazon_gen = collector.generate_sample_data('amazon', 50)
            if amazon_gen is not None:
                datasets['amazon_generated'] = amazon_gen
                print(f"Generated Amazon data: {len(amazon_gen)} records")
        
        if args.source in ['social_media', 'all']:
            social_gen = collector.generate_sample_data('social_media', 50)
            if social_gen is not None:
                datasets['social_media_generated'] = social_gen
                print(f"Generated social media data: {len(social_gen)} records")
        
        if args.source in ['news', 'all']:
            news_gen = collector.generate_sample_data('news', 30)
            if news_gen is not None:
                datasets['news_generated'] = news_gen
                print(f"Generated news data: {len(news_gen)} records")
    
    if not datasets:
        print("No data available for analysis. Use --generate flag to create sample data.")
        return
    
    # Perform sentiment analysis
    print("\n" + "=" * 40)
    print("SENTIMENT ANALYSIS RESULTS")
    print("=" * 40)
    
    all_results = {}
    
    for source_name, data in datasets.items():
        print(f"\nAnalyzing {source_name} data...")
        
        # Determine text column based on source type
        if 'review_text' in data.columns:
            text_column = 'review_text'
        elif 'post_text' in data.columns:
            text_column = 'post_text'
        elif 'headline' in data.columns:
            text_column = 'headline'
        elif 'content' in data.columns:
            text_column = 'content'
        else:
            # Try to find any text column
            text_columns = [col for col in data.columns if data[col].dtype == 'object' and len(data[col].iloc[0]) > 10]
            if text_columns:
                text_column = text_columns[0]
            else:
                print(f"No suitable text column found in {source_name} data")
                continue
        
        # Perform sentiment analysis
        sentiment_results = analyzer.analyze_dataset(data, text_column)
        all_results[source_name] = sentiment_results
        
        # Display summary statistics
        sentiment_counts = sentiment_results['sentiment'].value_counts()
        print(f"Sentiment distribution for {source_name}:")
        for sentiment, count in sentiment_counts.items():
            percentage = (count / len(sentiment_results)) * 100
            print(f"  {sentiment}: {count} ({percentage:.1f}%)")
        
        # Show average confidence
        avg_confidence = sentiment_results['confidence'].mean()
        print(f"  Average confidence: {avg_confidence:.2f}")
    
    # Create visualizations if requested
    if args.visualize and all_results:
        print("\nGenerating visualizations...")
        
        # Create combined sentiment distribution
        plt.figure(figsize=(15, 10))
        
        # Plot 1: Combined sentiment distribution
        plt.subplot(2, 2, 1)
        combined_sentiments = pd.concat([df['sentiment'] for df in all_results.values()])
        sentiment_counts = combined_sentiments.value_counts()
        plt.pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%')
        plt.title('Overall Sentiment Distribution')
        
        # Plot 2: Sentiment by source
        plt.subplot(2, 2, 2)
        source_sentiments = {}
        for source, df in all_results.items():
            source_sentiments[source] = df['sentiment'].value_counts()
        
        sentiment_df = pd.DataFrame(source_sentiments).fillna(0)
        sentiment_df.plot(kind='bar', ax=plt.gca())
        plt.title('Sentiment Distribution by Source')
        plt.xlabel('Sentiment')
        plt.ylabel('Count')
        plt.legend(title='Source')
        plt.xticks(rotation=45)
        
        # Plot 3: Confidence distribution
        plt.subplot(2, 2, 3)
        confidences = pd.concat([df['confidence'] for df in all_results.values()])
        plt.hist(confidences, bins=20, alpha=0.7, edgecolor='black')
        plt.title('Confidence Score Distribution')
        plt.xlabel('Confidence Score')
        plt.ylabel('Frequency')
        
        # Plot 4: Compound score distribution
        plt.subplot(2, 2, 4)
        compounds = pd.concat([df['compound'] for df in all_results.values()])
        plt.hist(compounds, bins=20, alpha=0.7, edgecolor='black', color='orange')
        plt.title('Compound Score Distribution')
        plt.xlabel('Compound Score')
        plt.ylabel('Frequency')
        
        plt.tight_layout()
        plt.show()
        
        # Show sample results
        print("\nSample sentiment analysis results:")
        for source, df in all_results.items():
            sample = df.head(3)
            print(f"\n{source.upper()} - Sample Results:")
            for i, (idx, row) in enumerate(sample.iterrows()):
                print(f"  {i+1}. Sentiment: {row['sentiment']} (Confidence: {row['confidence']:.2f})")
    
    # Save results to CSV
    for source, results in all_results.items():
        output_filename = f"{source}_sentiment_results.csv"
        results.to_csv(f"data/{output_filename}", index=False)
        print(f"Results saved to data/{output_filename}")
    
    print("\nAnalysis complete!")

if __name__ == "__main__":
    main()
