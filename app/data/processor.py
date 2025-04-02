"""
Data processing module for ingesting, cleaning, and preprocessing pricing and sales data.
"""
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from dotenv import load_dotenv
from sqlalchemy.exc import SQLAlchemyError

from app.data.database import Session, init_db
from app.data.schema import Product, Sale, CompetitorPrice, MarketFactor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

class DataProcessor:
    """Class for processing pricing and sales data."""
    
    def __init__(self):
        """Initialize the data processor."""
        self.session = Session()
    
    def __del__(self):
        """Close the session when the object is destroyed."""
        if hasattr(self, 'session'):
            self.session.close()
    
    def load_csv_data(self, file_path, data_type):
        """
        Load data from a CSV file.
        
        Args:
            file_path (str): Path to the CSV file
            data_type (str): Type of data to load ('products', 'sales', 'competitor_prices', 'market_factors')
            
        Returns:
            DataFrame: Loaded data as a pandas DataFrame
        """
        try:
            df = pd.read_csv(file_path)
            logger.info(f"Successfully loaded {data_type} data from {file_path}")
            return df
        except Exception as e:
            logger.error(f"Error loading {data_type} data: {e}")
            return None
    
    def clean_product_data(self, df):
        """
        Clean and validate product data.
        
        Args:
            df (DataFrame): Raw product data
            
        Returns:
            DataFrame: Cleaned product data
        """
        # Make a copy to avoid SettingWithCopyWarning
        clean_df = df.copy()
        
        # Drop duplicates
        clean_df.drop_duplicates(subset=['product_id'], keep='first', inplace=True)
        
        # Handle missing values
        required_columns = ['product_id', 'name', 'category', 'base_cost', 'min_price', 'max_price', 'current_price']
        for col in required_columns:
            if col in clean_df.columns and clean_df[col].isnull().any():
                logger.warning(f"Found missing values in required column: {col}")
                # For demonstration, we'll drop rows with missing required values
                clean_df.dropna(subset=[col], inplace=True)
        
        # Validate price constraints (min_price <= current_price <= max_price)
        invalid_prices = clean_df[(clean_df['current_price'] < clean_df['min_price']) | 
                                 (clean_df['current_price'] > clean_df['max_price'])]
        if not invalid_prices.empty:
            logger.warning(f"Found {len(invalid_prices)} products with invalid price constraints")
            # Fix invalid prices by capping them within bounds
            clean_df.loc[clean_df['current_price'] < clean_df['min_price'], 'current_price'] = clean_df['min_price']
            clean_df.loc[clean_df['current_price'] > clean_df['max_price'], 'current_price'] = clean_df['max_price']
        
        # Add timestamps if not present
        if 'created_at' not in clean_df.columns:
            clean_df['created_at'] = datetime.utcnow()
        if 'updated_at' not in clean_df.columns:
            clean_df['updated_at'] = datetime.utcnow()
            
        return clean_df
    
    def clean_sales_data(self, df):
        """
        Clean and validate sales data.
        
        Args:
            df (DataFrame): Raw sales data
            
        Returns:
            DataFrame: Cleaned sales data
        """
        # Make a copy to avoid SettingWithCopyWarning
        clean_df = df.copy()
        
        # Convert date strings to datetime objects
        if 'date' in clean_df.columns and clean_df['date'].dtype == 'object':
            clean_df['date'] = pd.to_datetime(clean_df['date'], errors='coerce')
            # Drop rows with invalid dates
            clean_df = clean_df.dropna(subset=['date'])
        
        # Calculate total_revenue if missing
        if 'total_revenue' not in clean_df.columns and all(col in clean_df.columns for col in ['price', 'quantity']):
            clean_df['total_revenue'] = clean_df['price'] * clean_df['quantity']
        
        # Remove negative quantities or prices
        clean_df = clean_df[(clean_df['quantity'] > 0) & (clean_df['price'] > 0)]
        
        # Check for product_id foreign key constraint
        valid_product_ids = self.get_valid_product_ids()
        if valid_product_ids:
            clean_df = clean_df[clean_df['product_id'].isin(valid_product_ids)]
        
        return clean_df
    
    def clean_competitor_price_data(self, df):
        """
        Clean and validate competitor price data.
        
        Args:
            df (DataFrame): Raw competitor price data
            
        Returns:
            DataFrame: Cleaned competitor price data
        """
        clean_df = df.copy()
        
        # Convert date_observed to datetime
        if 'date_observed' in clean_df.columns:
            clean_df['date_observed'] = pd.to_datetime(clean_df['date_observed'], errors='coerce')
            clean_df.dropna(subset=['date_observed'], inplace=True)
        else:
            clean_df['date_observed'] = datetime.utcnow()
        
        # Set is_on_sale to False if not provided
        if 'is_on_sale' not in clean_df.columns:
            clean_df['is_on_sale'] = False
        
        # Filter out negative or extremely high prices
        clean_df = clean_df[clean_df['price'] > 0]
        
        # Check for product_id foreign key constraint
        valid_product_ids = self.get_valid_product_ids()
        if valid_product_ids:
            clean_df = clean_df[clean_df['product_id'].isin(valid_product_ids)]
        
        return clean_df
    
    def get_valid_product_ids(self):
        """Get a list of valid product IDs from the database."""
        try:
            product_ids = [p[0] for p in self.session.query(Product.product_id).all()]
            return product_ids
        except SQLAlchemyError as e:
            logger.error(f"Database error when fetching product IDs: {e}")
            return []
    
    def insert_products(self, df):
        """Insert product data into the database."""
        try:
            for _, row in df.iterrows():
                product = Product(
                    product_id=row['product_id'],
                    name=row['name'],
                    category=row['category'],
                    subcategory=row.get('subcategory'),
                    base_cost=row['base_cost'],
                    min_price=row['min_price'],
                    max_price=row['max_price'],
                    current_price=row['current_price'],
                    created_at=row.get('created_at', datetime.utcnow()),
                    updated_at=row.get('updated_at', datetime.utcnow())
                )
                self.session.merge(product)  # Use merge to handle both inserts and updates
            self.session.commit()
            logger.info(f"Successfully inserted {len(df)} products")
        except SQLAlchemyError as e:
            self.session.rollback()
            logger.error(f"Database error when inserting products: {e}")
    
    def insert_sales(self, df):
        """Insert sales data into the database."""
        try:
            inserted_count = 0
            for _, row in df.iterrows():
                sale = Sale(
                    product_id=row['product_id'],
                    date=row['date'],
                    quantity=row['quantity'],
                    price=row['price'],
                    total_revenue=row['total_revenue'],
                    promotion_id=row.get('promotion_id'),
                    store_id=row.get('store_id')
                )
                self.session.add(sale)
                inserted_count += 1
                # Commit in batches to avoid memory issues with large datasets
                if inserted_count % 1000 == 0:
                    self.session.commit()
            self.session.commit()
            logger.info(f"Successfully inserted {inserted_count} sales records")
        except SQLAlchemyError as e:
            self.session.rollback()
            logger.error(f"Database error when inserting sales: {e}")
    
    def insert_competitor_prices(self, df):
        """Insert competitor price data into the database."""
        try:
            for _, row in df.iterrows():
                comp_price = CompetitorPrice(
                    product_id=row['product_id'],
                    competitor_name=row['competitor_name'],
                    price=row['price'],
                    date_observed=row['date_observed'],
                    is_on_sale=row.get('is_on_sale', False),
                    url=row.get('url')
                )
                self.session.add(comp_price)
            self.session.commit()
            logger.info(f"Successfully inserted {len(df)} competitor price records")
        except SQLAlchemyError as e:
            self.session.rollback()
            logger.error(f"Database error when inserting competitor prices: {e}")
    
    def insert_market_factors(self, df):
        """Insert market factor data into the database."""
        try:
            for _, row in df.iterrows():
                factor = MarketFactor(
                    factor_name=row['factor_name'],
                    factor_value=row['factor_value'],
                    date=row['date'],
                    category=row.get('category'),
                    description=row.get('description')
                )
                self.session.add(factor)
            self.session.commit()
            logger.info(f"Successfully inserted {len(df)} market factor records")
        except SQLAlchemyError as e:
            self.session.rollback()
            logger.error(f"Database error when inserting market factors: {e}")
    
    def process_data_file(self, file_path, data_type):
        """
        Process a data file and insert it into the database.
        
        Args:
            file_path (str): Path to the data file
            data_type (str): Type of data to process ('products', 'sales', 'competitor_prices', 'market_factors')
        """
        # Load data
        df = self.load_csv_data(file_path, data_type)
        if df is None:
            return
        
        # Clean data based on type
        if data_type == 'products':
            clean_df = self.clean_product_data(df)
            self.insert_products(clean_df)
        elif data_type == 'sales':
            clean_df = self.clean_sales_data(df)
            self.insert_sales(clean_df)
        elif data_type == 'competitor_prices':
            clean_df = self.clean_competitor_price_data(df)
            self.insert_competitor_prices(clean_df)
        elif data_type == 'market_factors':
            # Implement market factor cleaning if needed
            self.insert_market_factors(df)
        else:
            logger.warning(f"Unknown data type: {data_type}")

def main():
    """Main function to run the data processing."""
    # Initialize the database
    init_db()
    
    # Create DataProcessor instance
    processor = DataProcessor()
    
    # Get the project root directory
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_dir = os.path.join(project_root, 'data')
    
    # Define data files to process
    data_files = [
        {'path': os.path.join(data_dir, 'products.csv'), 'type': 'products'},
        {'path': os.path.join(data_dir, 'sales.csv'), 'type': 'sales'},
        {'path': os.path.join(data_dir, 'competitor_prices.csv'), 'type': 'competitor_prices'},
        {'path': os.path.join(data_dir, 'market_factors.csv'), 'type': 'market_factors'},
    ]
    
    # Process each file
    for file_info in data_files:
        if os.path.exists(file_info['path']):
            logger.info(f"Processing {file_info['path']}...")
            processor.process_data_file(file_info['path'], file_info['type'])
        else:
            logger.warning(f"File not found: {file_info['path']}")
    
    logger.info("Data processing completed")

if __name__ == "__main__":
    main() 