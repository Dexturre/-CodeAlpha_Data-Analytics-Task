"""
Data Visualization Portfolio Project

This script demonstrates various data visualization techniques using Python libraries:
Matplotlib, Seaborn, and Plotly. It creates multiple types of charts and visualizations
for a comprehensive data visualization portfolio.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from statsmodels.tsa.seasonal import seasonal_decompose

# Set style for better visuals
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")
print("All libraries imported successfully!")

def create_sample_data():
    """Create sample datasets for visualization."""
    print("Creating sample datasets...")
    
    # Create sample sales data
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', '2023-12-31', freq='D')
    sales_data = pd.DataFrame({
        'date': dates,
        'sales': np.random.normal(1000, 200, len(dates)) + 
                 np.sin(np.arange(len(dates)) * 0.1) * 300,
        'customers': np.random.poisson(50, len(dates)),
        'region': np.random.choice(['North', 'South', 'East', 'West'], len(dates)),
        'product_category': np.random.choice(['Electronics', 'Clothing', 'Food', 'Books'], len(dates))
    })

    # Add some seasonality and trends
    sales_data['sales'] = sales_data['sales'] + (sales_data['date'].dt.month * 20)
    sales_data['sales'] = sales_data['sales'].abs()  # Ensure positive values

    # Create customer demographics data
    customer_data = pd.DataFrame({
        'age': np.random.normal(35, 10, 1000),
        'income': np.random.normal(50000, 15000, 1000),
        'spending_score': np.random.normal(50, 15, 1000),
        'gender': np.random.choice(['Male', 'Female'], 1000),
        'region': np.random.choice(['North', 'South', 'East', 'West'], 1000)
    })

    # Create product performance data
    product_data = pd.DataFrame({
        'product': [f'Product_{i}' for i in range(1, 21)],
        'sales_volume': np.random.randint(100, 1000, 20),
        'profit_margin': np.random.uniform(0.1, 0.4, 20),
        'category': np.random.choice(['Electronics', 'Clothing', 'Food', 'Books'], 20)
    })

    print(f"Sales data shape: {sales_data.shape}")
    print(f"Customer data shape: {customer_data.shape}")
    print(f"Product data shape: {product_data.shape}")
    
    return sales_data, customer_data, product_data

def matplotlib_visualizations(sales_data, customer_data):
    """Create basic visualizations using Matplotlib."""
    print("\nCreating Matplotlib visualizations...")
    
    # Line chart - Sales trend over time
    plt.figure(figsize=(12, 6))
    monthly_sales = sales_data.groupby(sales_data['date'].dt.to_period('M'))['sales'].sum()
    plt.plot(monthly_sales.index.astype(str), monthly_sales.values, marker='o', linewidth=2, markersize=6)
    plt.title('Monthly Sales Trend (2023)', fontsize=16, fontweight='bold')
    plt.xlabel('Month', fontsize=12)
    plt.ylabel('Total Sales ($)', fontsize=12)
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('matplotlib_sales_trend.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Bar chart - Sales by region
    plt.figure(figsize=(10, 6))
    region_sales = sales_data.groupby('region')['sales'].sum()
    plt.bar(region_sales.index, region_sales.values, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
    plt.title('Total Sales by Region', fontsize=16, fontweight='bold')
    plt.xlabel('Region', fontsize=12)
    plt.ylabel('Total Sales ($)', fontsize=12)
    plt.xticks(rotation=0)

    # Add value labels on bars
    for i, v in enumerate(region_sales.values):
        plt.text(i, v + 1000, f'${v:,.0f}', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig('matplotlib_region_sales.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Histogram - Customer age distribution
    plt.figure(figsize=(10, 6))
    plt.hist(customer_data['age'], bins=20, edgecolor='black', alpha=0.7, color='#6A0DAD')
    plt.title('Customer Age Distribution', fontsize=16, fontweight='bold')
    plt.xlabel('Age', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('matplotlib_age_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()

def seaborn_visualizations(sales_data, customer_data):
    """Create advanced visualizations using Seaborn."""
    print("\nCreating Seaborn visualizations...")
    
    # Box plot - Sales distribution by region
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=sales_data, x='region', y='sales', palette='Set2')
    plt.title('Sales Distribution by Region', fontsize=16, fontweight='bold')
    plt.xlabel('Region', fontsize=12)
    plt.ylabel('Sales ($)', fontsize=12)
    plt.tight_layout()
    plt.savefig('seaborn_region_boxplot.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Heatmap - Correlation matrix
    plt.figure(figsize=(10, 8))
    correlation_matrix = customer_data[['age', 'income', 'spending_score']].corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                square=True, linewidths=0.5, cbar_kws={"shrink": .8})
    plt.title('Customer Data Correlation Matrix', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('seaborn_correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Violin plot - Income distribution by gender and region
    plt.figure(figsize=(14, 8))
    sns.violinplot(data=customer_data, x='region', y='income', hue='gender', 
                   split=True, palette='pastel', inner='quartile')
    plt.title('Income Distribution by Region and Gender', fontsize=16, fontweight='bold')
    plt.xlabel('Region', fontsize=12)
    plt.ylabel('Income ($)', fontsize=12)
    plt.legend(title='Gender', loc='upper right')
    plt.tight_layout()
    plt.savefig('seaborn_income_violin.png', dpi=300, bbox_inches='tight')
    plt.show()

def plotly_visualizations(sales_data, customer_data, product_data):
    """Create interactive visualizations using Plotly."""
    print("\nCreating Plotly interactive visualizations...")
    
    # Interactive line chart
    fig = px.line(sales_data, x='date', y='sales', 
                  title='Daily Sales Trend (2023) - Interactive',
                  labels={'sales': 'Sales ($)', 'date': 'Date'})
    fig.update_layout(
        hovermode='x unified',
        showlegend=False,
        font=dict(size=12),
        plot_bgcolor='white'
    )
    fig.update_traces(line=dict(width=2.5))
    fig.write_html('plotly_sales_trend.html')
    fig.show()

    # Interactive scatter plot
    fig = px.scatter(customer_data, x='age', y='income', color='gender',
                     size='spending_score', hover_data=['region'],
                     title='Customer Age vs Income by Gender',
                     labels={'age': 'Age', 'income': 'Income ($)', 'gender': 'Gender'})
    fig.update_layout(
        font=dict(size=12),
        plot_bgcolor='white'
    )
    fig.write_html('plotly_customer_analysis.html')
    fig.show()

    # Bubble chart - Product performance
    fig = px.scatter(product_data, x='sales_volume', y='profit_margin',
                     size='sales_volume', color='category',
                     hover_name='product', size_max=60,
                     title='Product Performance: Sales Volume vs Profit Margin',
                     labels={'sales_volume': 'Sales Volume', 
                             'profit_margin': 'Profit Margin',
                             'category': 'Product Category'})
    fig.update_layout(
        font=dict(size=12),
        plot_bgcolor='white'
    )
    fig.write_html('plotly_product_performance.html')
    fig.show()

def create_dashboard(sales_data, customer_data, product_data):
    """Create a comprehensive dashboard with multiple visualizations."""
    print("\nCreating comprehensive dashboard...")
    
    # Create dashboard with subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Sales Trend', 'Regional Distribution', 
                       'Customer Age vs Income', 'Product Performance'),
        specs=[[{"type": "scatter"}, {"type": "bar"}],
               [{"type": "scatter"}, {"type": "bar"}]]
    )

    # Sales trend
    monthly_sales = sales_data.groupby(sales_data['date'].dt.to_period('M'))['sales'].sum()
    fig.add_trace(
        go.Scatter(x=monthly_sales.index.astype(str), y=monthly_sales.values,
                   mode='lines+markers', name='Monthly Sales'),
        row=1, col=1
    )

    # Regional distribution
    region_sales = sales_data.groupby('region')['sales'].sum()
    fig.add_trace(
        go.Bar(x=region_sales.index, y=region_sales.values, name='Regional Sales'),
        row=1, col=2
    )

    # Customer age vs income
    fig.add_trace(
        go.Scatter(x=customer_data['age'], y=customer_data['income'],
                   mode='markers', name='Customers',
                   marker=dict(size=8, opacity=0.6)),
        row=2, col=1
    )

    # Product performance
    fig.add_trace(
        go.Bar(x=product_data['product'], y=product_data['sales_volume'],
               name='Product Sales', marker_color='lightblue'),
        row=2, col=2
    )

    # Update layout
    fig.update_layout(
        height=800,
        title_text="Comprehensive Sales Dashboard",
        showlegend=False,
        font=dict(size=10)
    )

    # Update axes
    fig.update_xaxes(title_text="Month", row=1, col=1)
    fig.update_yaxes(title_text="Sales ($)", row=1, col=1)
    fig.update_xaxes(title_text="Region", row=1, col=2)
    fig.update_yaxes(title_text="Sales ($)", row=1, col=2)
    fig.update_xaxes(title_text="Age", row=2, col=1)
    fig.update_yaxes(title_text="Income ($)", row=2, col=1)
    fig.update_xaxes(title_text="Product", row=2, col=2)
    fig.update_yaxes(title_text="Sales Volume", row=2, col=2)

    fig.write_html('comprehensive_dashboard.html')
    fig.show()

def generate_insights(sales_data, customer_data):
    """Generate data insights and recommendations."""
    print("\n📊 GENERATING DATA INSIGHTS")
    print("=" * 50)

    # Overall sales performance
    total_sales = sales_data['sales'].sum()
    avg_daily_sales = sales_data['sales'].mean()
    print(f"1. Total Annual Sales: ${total_sales:,.2f}")
    print(f"   Average Daily Sales: ${avg_daily_sales:,.2f}")

    # Regional performance
    region_performance = sales_data.groupby('region')['sales'].agg(['sum', 'mean', 'count'])
    print("\n2. Regional Performance:")
    for region in region_performance.index:
        sales_sum = region_performance.loc[region, 'sum']
        sales_mean = region_performance.loc[region, 'mean']
        print(f"   {region}: ${sales_sum:,.2f} total (${sales_mean:,.2f} avg per day)")

    # Product category analysis
    category_performance = sales_data.groupby('product_category')['sales'].sum().sort_values(ascending=False)
    print(f"\n3. Best Performing Category: {category_performance.index[0]} (${category_performance.iloc[0]:,.2f})")

    # Customer demographics
    avg_age = customer_data['age'].mean()
    avg_income = customer_data['income'].mean()
    print(f"\n4. Customer Demographics:")
    print(f"   Average Age: {avg_age:.1f} years")
    print(f"   Average Income: ${avg_income:,.2f}")

    # Correlation insights
    corr_age_income = customer_data['age'].corr(customer_data['income'])
    print(f"\n5. Correlation between Age and Income: {corr_age_income:.3f}")

    print("\n" + "=" * 50)
    print("🎯 RECOMMENDATIONS:")
    print("• Focus marketing efforts on top-performing regions")
    print("• Expand product offerings in the best-performing category")
    print("• Target customers in the 30-40 age range for highest ROI")
    print("• Monitor seasonal trends for inventory planning")
    print("• Consider regional pricing strategies based on performance")

def main():
    """Main function to run the complete data visualization project."""
    print("🚀 Starting Data Visualization Portfolio Project")
    print("=" * 50)
    
    # Create sample data
    sales_data, customer_data, product_data = create_sample_data()
    
    # Create visualizations
    matplotlib_visualizations(sales_data, customer_data)
    seaborn_visualizations(sales_data, customer_data)
    plotly_visualizations(sales_data, customer_data, product_data)
    create_dashboard(sales_data, customer_data, product_data)
    
    # Generate insights
    generate_insights(sales_data, customer_data)
    
    print("\n" + "=" * 50)
    print("✅ Project completed successfully!")
    print("📁 Files created:")
    print("   - matplotlib_sales_trend.png")
    print("   - matplotlib_region_sales.png")
    print("   - matplotlib_age_distribution.png")
    print("   - seaborn_region_boxplot.png")
    print("   - seaborn_correlation_heatmap.png")
    print("   - seaborn_income_violin.png")
    print("   - plotly_sales_trend.html")
    print("   - plotly_customer_analysis.html")
    print("   - plotly_product_performance.html")
    print("   - comprehensive_dashboard.html")

if __name__ == "__main__":
    main()
