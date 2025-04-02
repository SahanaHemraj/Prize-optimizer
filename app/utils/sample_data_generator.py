"""
Sample data generator for the price optimization system.

This module creates sample data for testing and demonstration purposes.
"""
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import csv
import logging
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Create data directory
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'data')
os.makedirs(DATA_DIR, exist_ok=True)

class SampleDataGenerator:
    """Class for generating sample data."""
    
    def __init__(self, num_products=50, num_competitors=3, days_of_history=180):
        """
        Initialize the sample data generator.
        
        Args:
            num_products (int): Number of products to generate
            num_competitors (int): Number of competitors
            days_of_history (int): Number of days of historical data to generate
        """
        self.num_products = num_products
        self.num_competitors = num_competitors
        self.days_of_history = days_of_history
        self.categories = ['Electronics', 'Clothing', 'Home & Kitchen', 'Sports', 'Toys', 'Beauty', 'Books']
        self.subcategories = {
            'Electronics': ['Smartphones', 'Laptops', 'Headphones', 'Tablets', 'Cameras'],
            'Clothing': ['Shirts', 'Pants', 'Dresses', 'Shoes', 'Accessories'],
            'Home & Kitchen': ['Appliances', 'Cookware', 'Furniture', 'Decor', 'Bedding'],
            'Sports': ['Fitness', 'Outdoor', 'Team Sports', 'Water Sports', 'Cycling'],
            'Toys': ['Educational', 'Action Figures', 'Board Games', 'Dolls', 'Remote Control'],
            'Beauty': ['Skincare', 'Makeup', 'Haircare', 'Fragrances', 'Bath & Body'],
            'Books': ['Fiction', 'Non-fiction', 'Children', 'Reference', 'Cookbooks']
        }
        self.competitor_names = [
            'CompetitorA', 'CompetitorB', 'CompetitorC', 'CompetitorD', 'CompetitorE'
        ]
        self.product_name_prefixes = [
            'Premium', 'Ultra', 'Deluxe', 'Classic', 'Pro', 'Super', 'Elite', 'Eco', 'Smart', 'Max'
        ]
        
        # Set random seed for reproducibility
        np.random.seed(42)
        random.seed(42)
    
    def generate_product_data(self):
        """
        Generate sample product data.
        
        Returns:
            DataFrame: Generated product data
        """
        products = []
        
        for i in range(1, self.num_products + 1):
            # Generate product ID
            product_id = f"P{i:04d}"
            
            # Randomly select category and subcategory
            category = random.choice(self.categories)
            subcategory = random.choice(self.subcategories[category])
            
            # Generate product name
            prefix = random.choice(self.product_name_prefixes)
            name = f"{prefix} {subcategory} {random.randint(100, 999)}"
            
            # Generate price information with realistic constraints
            base_cost = round(random.uniform(10, 500), 2)
            min_price = round(base_cost * 1.1, 2)  # 10% minimum markup
            max_price = round(base_cost * 2.5, 2)  # Up to 150% markup
            current_price = round(random.uniform(min_price, max_price), 2)
            
            # Add product
            products.append({
                'product_id': product_id,
                'name': name,
                'category': category,
                'subcategory': subcategory,
                'base_cost': base_cost,
                'min_price': min_price,
                'max_price': max_price,
                'current_price': current_price,
                'created_at': datetime.utcnow().isoformat(),
                'updated_at': datetime.utcnow().isoformat()
            })
        
        return pd.DataFrame(products)
    
    def generate_sales_data(self, products_df):
        """
        Generate sample sales data.
        
        Args:
            products_df (DataFrame): Product data
            
        Returns:
            DataFrame: Generated sales data
        """
        sales = []
        
        # Parameters for the price elasticity model
        base_demand = 100  # Base daily demand at reference price
        noise_level = 0.2  # Random noise level
        
        # End date for the data generation
        end_date = datetime.utcnow()
        
        for _, product in products_df.iterrows():
            product_id = product['product_id']
            
            # Set product-specific parameters
            elasticity = random.uniform(-1.5, -0.5)  # Price elasticity of demand
            reference_price = product['current_price']
            
            # Generate data for each day in the history
            for day in range(self.days_of_history):
                date = end_date - timedelta(days=self.days_of_history - day)
                
                # Add some price variation over time
                price_variation = 0.1  # 10% variation
                price = round(reference_price * (1 + random.uniform(-price_variation, price_variation)), 2)
                
                # Ensure price is within min and max bounds
                price = max(product['min_price'], min(product['max_price'], price))
                
                # Calculate demand based on price elasticity model: Q = Q0 * (P/P0)^elasticity
                price_ratio = price / reference_price
                expected_demand = base_demand * (price_ratio ** elasticity)
                
                # Add seasonality effects
                day_of_week = date.weekday()
                month = date.month
                
                # Weekend effect (higher demand on weekends)
                if day_of_week >= 5:  # Saturday and Sunday
                    expected_demand *= 1.2
                
                # Monthly seasonality (higher in certain months)
                monthly_factors = {
                    1: 0.9,   # January
                    2: 0.85,  # February
                    3: 0.95,  # March
                    4: 1.0,   # April
                    5: 1.05,  # May
                    6: 1.1,   # June
                    7: 1.15,  # July
                    8: 1.2,   # August
                    9: 1.1,   # September
                    10: 1.05, # October
                    11: 1.2,  # November (Black Friday)
                    12: 1.3   # December (Holiday season)
                }
                expected_demand *= monthly_factors[month]
                
                # Add random noise
                actual_demand = max(0, np.random.normal(expected_demand, expected_demand * noise_level))
                quantity = int(actual_demand)
                
                # Skip days with zero quantity
                if quantity <= 0:
                    continue
                
                # Calculate total revenue
                total_revenue = price * quantity
                
                # Add occasional promotions
                promotion_id = None
                if random.random() < 0.1:  # 10% chance of promotion
                    promotion_id = f"PROMO{random.randint(1000, 9999)}"
                
                # Add store ID for multi-store retailers
                store_id = f"STORE{random.randint(1, 5)}"
                
                # Add sale
                sales.append({
                    'product_id': product_id,
                    'date': date.isoformat(),
                    'quantity': quantity,
                    'price': price,
                    'total_revenue': total_revenue,
                    'promotion_id': promotion_id,
                    'store_id': store_id
                })
        
        return pd.DataFrame(sales)
    
    def generate_competitor_price_data(self, products_df):
        """
        Generate sample competitor price data.
        
        Args:
            products_df (DataFrame): Product data
            
        Returns:
            DataFrame: Generated competitor price data
        """
        competitor_prices = []
        
        # Select competitors
        competitors = random.sample(self.competitor_names, self.num_competitors)
        
        # End date for the data generation
        end_date = datetime.utcnow()
        
        for _, product in products_df.iterrows():
            product_id = product['product_id']
            
            # Competitors update prices less frequently than our daily sales
            # Generate snapshot days for each competitor
            for competitor in competitors:
                # Each competitor has a different update frequency
                if competitor == 'CompetitorA':
                    update_frequency = 7  # Weekly
                elif competitor == 'CompetitorB':
                    update_frequency = 14  # Bi-weekly
                else:
                    update_frequency = 30  # Monthly
                
                # Generate competitor price snapshots
                for day in range(0, self.days_of_history, update_frequency):
                    date = end_date - timedelta(days=self.days_of_history - day)
                    
                    # Competitor pricing strategy - relative to our price
                    our_price = product['current_price']
                    
                    if competitor == 'CompetitorA':
                        # CompetitorA tends to be slightly cheaper
                        price_factor = random.uniform(0.9, 0.98)
                    elif competitor == 'CompetitorB':
                        # CompetitorB tends to be slightly more expensive (premium positioning)
                        price_factor = random.uniform(1.02, 1.1)
                    else:
                        # Other competitors have more random pricing
                        price_factor = random.uniform(0.85, 1.15)
                    
                    price = round(our_price * price_factor, 2)
                    
                    # Occasionally the competitor has a sale
                    is_on_sale = random.random() < 0.15  # 15% chance of sale
                    if is_on_sale:
                        price = round(price * 0.9, 2)  # 10% off
                    
                    # Add competitor price
                    competitor_prices.append({
                        'product_id': product_id,
                        'competitor_name': competitor,
                        'price': price,
                        'date_observed': date.isoformat(),
                        'is_on_sale': is_on_sale,
                        'url': f"https://www.{competitor.lower()}.com/products/{product_id}"
                    })
        
        return pd.DataFrame(competitor_prices)
    
    def generate_market_factor_data(self):
        """
        Generate sample market factor data.
        
        Returns:
            DataFrame: Generated market factor data
        """
        market_factors = []
        
        # Define market factors to track
        factors = [
            {'name': 'Consumer Confidence Index', 'min': 70, 'max': 130, 'category': None},
            {'name': 'Inflation Rate', 'min': 0, 'max': 5, 'category': None},
            {'name': 'Unemployment Rate', 'min': 3, 'max': 8, 'category': None},
            {'name': 'Electronics Price Index', 'min': 90, 'max': 110, 'category': 'Electronics'},
            {'name': 'Clothing Price Index', 'min': 90, 'max': 110, 'category': 'Clothing'},
            {'name': 'Home Goods Price Index', 'min': 95, 'max': 105, 'category': 'Home & Kitchen'},
            {'name': 'Retail Sales Growth', 'min': -2, 'max': 4, 'category': None}
        ]
        
        # End date for the data generation
        end_date = datetime.utcnow()
        
        # Generate monthly market factors
        for factor in factors:
            # Start with a random value in the middle of the range
            value = (factor['min'] + factor['max']) / 2
            
            # Generate data for each month
            months = self.days_of_history // 30
            for month in range(months + 1):
                date = end_date - timedelta(days=self.days_of_history - month * 30)
                
                # Add a slight random walk to the value
                random_change = random.uniform(-0.05, 0.05) * (factor['max'] - factor['min'])
                value += random_change
                
                # Ensure value stays within range
                value = max(factor['min'], min(factor['max'], value))
                
                # Add seasonal effects for certain factors
                month_num = date.month
                if factor['name'] == 'Retail Sales Growth' and month_num in [11, 12]:
                    # Retail sales increase during holiday season
                    value += 1.5
                elif factor['name'] == 'Consumer Confidence Index' and month_num in [1, 2]:
                    # Consumer confidence often dips after holidays
                    value -= 5
                
                # Add market factor
                market_factors.append({
                    'factor_name': factor['name'],
                    'factor_value': round(value, 2),
                    'date': date.isoformat(),
                    'category': factor['category'],
                    'description': f"Monthly {factor['name']} data point"
                })
        
        return pd.DataFrame(market_factors)
    
    def save_data_to_csv(self, df, filename):
        """
        Save generated data to a CSV file.
        
        Args:
            df (DataFrame): Data to save
            filename (str): Output filename
            
        Returns:
            str: Path to the saved file
        """
        filepath = os.path.join(DATA_DIR, filename)
        
        df.to_csv(filepath, index=False)
        logger.info(f"Saved {len(df)} records to {filepath}")
        
        return filepath
    
    def generate_all_data(self):
        """
        Generate all sample data.
        
        Returns:
            dict: Paths to the generated data files
        """
        logger.info(f"Generating sample data for {self.num_products} products over {self.days_of_history} days")
        
        # Generate product data
        products_df = self.generate_product_data()
        products_path = self.save_data_to_csv(products_df, 'products.csv')
        
        # Generate sales data
        sales_df = self.generate_sales_data(products_df)
        sales_path = self.save_data_to_csv(sales_df, 'sales.csv')
        
        # Generate competitor price data
        competitor_df = self.generate_competitor_price_data(products_df)
        competitor_path = self.save_data_to_csv(competitor_df, 'competitor_prices.csv')
        
        # Generate market factor data
        market_df = self.generate_market_factor_data()
        market_path = self.save_data_to_csv(market_df, 'market_factors.csv')
        
        return {
            'products': products_path,
            'sales': sales_path,
            'competitor_prices': competitor_path,
            'market_factors': market_path
        }

def main():
    """Main function to generate sample data."""
    generator = SampleDataGenerator(
        num_products=50,      # Number of products
        num_competitors=3,    # Number of competitors
        days_of_history=180   # Days of historical data
    )
    
    # Generate all data
    data_files = generator.generate_all_data()
    
    logger.info("Sample data generation completed")
    for data_type, file_path in data_files.items():
        logger.info(f"{data_type}: {file_path}")

if __name__ == "__main__":
    main() 