"""
Feature engineering for the price optimization system.
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from sqlalchemy import func, and_, desc
import statsmodels.api as sm

from app.data.database import Session
from app.data.schema import Product, Sale, CompetitorPrice, MarketFactor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class FeatureEngineer:
    """
    Class for generating features for price optimization models.
    """
    
    def __init__(self):
        """Initialize the feature engineer."""
        self.session = Session()
    
    def __del__(self):
        """Close the session when the object is destroyed."""
        if hasattr(self, 'session'):
            self.session.close()
            
    def get_sales_data(self, product_id=None, start_date=None, end_date=None):
        """
        Fetch sales data from the database with optional filters.
        
        Args:
            product_id (str, optional): Filter by product ID
            start_date (datetime, optional): Filter by start date
            end_date (datetime, optional): Filter by end date
            
        Returns:
            DataFrame: Sales data as a pandas DataFrame
        """
        query = self.session.query(Sale)
        
        if product_id:
            query = query.filter(Sale.product_id == product_id)
        if start_date:
            query = query.filter(Sale.date >= start_date)
        if end_date:
            query = query.filter(Sale.date <= end_date)
            
        sales = query.all()
        
        if not sales:
            logger.warning(f"No sales data found with the specified filters")
            return pd.DataFrame()
            
        # Convert to DataFrame
        sales_data = pd.DataFrame([
            {
                'sale_id': s.sale_id,
                'product_id': s.product_id,
                'date': s.date,
                'quantity': s.quantity,
                'price': s.price,
                'total_revenue': s.total_revenue,
                'promotion_id': s.promotion_id,
                'store_id': s.store_id
            } for s in sales
        ])
        
        return sales_data
    
    def get_competitor_data(self, product_id=None, start_date=None, end_date=None):
        """
        Fetch competitor price data from the database with optional filters.
        
        Args:
            product_id (str, optional): Filter by product ID
            start_date (datetime, optional): Filter by start date
            end_date (datetime, optional): Filter by end date
            
        Returns:
            DataFrame: Competitor price data as a pandas DataFrame
        """
        query = self.session.query(CompetitorPrice)
        
        if product_id:
            query = query.filter(CompetitorPrice.product_id == product_id)
        if start_date:
            query = query.filter(CompetitorPrice.date_observed >= start_date)
        if end_date:
            query = query.filter(CompetitorPrice.date_observed <= end_date)
            
        comp_prices = query.all()
        
        if not comp_prices:
            logger.warning(f"No competitor price data found with the specified filters")
            return pd.DataFrame()
            
        # Convert to DataFrame
        comp_data = pd.DataFrame([
            {
                'id': c.id,
                'product_id': c.product_id,
                'competitor_name': c.competitor_name,
                'price': c.price,
                'date_observed': c.date_observed,
                'is_on_sale': c.is_on_sale
            } for c in comp_prices
        ])
        
        return comp_data
    
    def get_market_factors(self, start_date=None, end_date=None, category=None):
        """
        Fetch market factor data from the database with optional filters.
        
        Args:
            start_date (datetime, optional): Filter by start date
            end_date (datetime, optional): Filter by end date
            category (str, optional): Filter by category
            
        Returns:
            DataFrame: Market factor data as a pandas DataFrame
        """
        query = self.session.query(MarketFactor)
        
        if start_date:
            query = query.filter(MarketFactor.date >= start_date)
        if end_date:
            query = query.filter(MarketFactor.date <= end_date)
        if category:
            query = query.filter(MarketFactor.category == category)
            
        factors = query.all()
        
        if not factors:
            logger.warning(f"No market factor data found with the specified filters")
            return pd.DataFrame()
            
        # Convert to DataFrame
        factor_data = pd.DataFrame([
            {
                'id': f.id,
                'factor_name': f.factor_name,
                'factor_value': f.factor_value,
                'date': f.date,
                'category': f.category
            } for f in factors
        ])
        
        return factor_data
    
    def calculate_price_elasticity(self, product_id, window_days=90):
        """
        Calculate price elasticity of demand for a product.
        
        Args:
            product_id (str): Product ID
            window_days (int): Number of days to look back
            
        Returns:
            float: Price elasticity of demand
        """
        end_date = datetime.utcnow()
        start_date = end_date - timedelta(days=window_days)
        
        sales_data = self.get_sales_data(product_id=product_id, start_date=start_date, end_date=end_date)
        
        if sales_data.empty or len(sales_data) < 5:  # Need enough data points
            logger.warning(f"Not enough sales data for product {product_id} to calculate price elasticity")
            return None
            
        # Group by date and price, since we need to analyze how quantity changes with price
        daily_data = sales_data.groupby(['date', 'price']).agg({'quantity': 'sum'}).reset_index()
        
        if len(daily_data) < 2:  # Need at least 2 different price points
            logger.warning(f"Not enough price variation for product {product_id} to calculate elasticity")
            return -0.8  # Return a default reasonable value
            
        try:
            # Log transform for elasticity calculation
            daily_data['log_price'] = np.log(daily_data['price'])
            daily_data['log_quantity'] = np.log(daily_data['quantity'])
            
            # Simple linear regression
            X = sm.add_constant(daily_data['log_price'])
            model = sm.OLS(daily_data['log_quantity'], X).fit()
            
            # The coefficient of log_price is the elasticity
            elasticity = model.params['log_price']
            
            logger.info(f"Calculated price elasticity for product {product_id}: {elasticity}")
            return elasticity
            
        except Exception as e:
            logger.error(f"Error calculating elasticity for product {product_id}: {e}")
            return -0.8  # Return a default reasonable value
    
    def get_competitor_price_stats(self, product_id, days=30):
        """
        Calculate competitor price statistics for a product.
        
        Args:
            product_id (str): Product ID
            days (int): Number of days to look back
            
        Returns:
            dict: Competitor price statistics
        """
        end_date = datetime.utcnow()
        start_date = end_date - timedelta(days=days)
        
        comp_data = self.get_competitor_data(product_id=product_id, start_date=start_date, end_date=end_date)
        
        if comp_data.empty:
            logger.warning(f"No competitor data for product {product_id}")
            return {
                'min_competitor_price': None,
                'max_competitor_price': None,
                'avg_competitor_price': None,
                'competitor_price_ratio': None,
                'total_competitors': 0
            }
            
        # Get product's current price
        product = self.session.query(Product).filter(Product.product_id == product_id).first()
        if not product:
            logger.warning(f"Product {product_id} not found in database")
            return None
            
        current_price = product.current_price
            
        # Calculate statistics
        stats = {
            'min_competitor_price': comp_data['price'].min(),
            'max_competitor_price': comp_data['price'].max(),
            'avg_competitor_price': comp_data['price'].mean(),
            'total_competitors': comp_data['competitor_name'].nunique()
        }
        
        # Calculate the ratio of our price to the average competitor price
        if stats['avg_competitor_price'] > 0:
            stats['competitor_price_ratio'] = current_price / stats['avg_competitor_price']
        else:
            stats['competitor_price_ratio'] = None
            
        return stats
    
    def extract_time_features(self, date):
        """
        Extract time-based features from a date.
        
        Args:
            date (datetime): Date to extract features from
            
        Returns:
            dict: Time-based features
        """
        return {
            'dayofweek': date.dayofweek,
            'quarter': date.quarter,
            'month': date.month,
            'year': date.year,
            'dayofyear': date.dayofyear,
            'is_weekend': 1 if date.dayofweek >= 5 else 0,
            'is_month_start': 1 if date.day == 1 else 0,
            'is_month_end': 1 if date.day == pd.Timestamp(date).days_in_month else 0
        }
    
    def generate_product_features(self, product_id, history_days=90, forecast_days=30):
        """
        Generate features for a product for both training and prediction.
        
        Args:
            product_id (str): Product ID
            history_days (int): Number of days of history to include
            forecast_days (int): Number of days to forecast
            
        Returns:
            DataFrame: Feature DataFrame for the product
        """
        end_date = datetime.utcnow()
        start_date = end_date - timedelta(days=history_days)
        
        # Get product information
        product = self.session.query(Product).filter(Product.product_id == product_id).first()
        if not product:
            logger.warning(f"Product {product_id} not found in database")
            return None
            
        # Get historical sales
        sales_data = self.get_sales_data(product_id=product_id, start_date=start_date, end_date=end_date)
        
        if sales_data.empty:
            logger.warning(f"No sales data found for product {product_id}")
            return None
            
        # Calculate price elasticity
        elasticity = self.calculate_price_elasticity(product_id)
        if elasticity is None:
            elasticity = -0.8  # Default price elasticity if cannot be calculated
            
        # Get competitor statistics
        comp_stats = self.get_competitor_price_stats(product_id)
            
        # Prepare date range for feature generation
        date_range = pd.date_range(start=start_date, end=end_date + timedelta(days=forecast_days), freq='D')
        
        # Create base DataFrame with dates
        features = pd.DataFrame({'date': date_range})
        
        # Add product static features
        features['product_id'] = product.product_id
        features['category'] = product.category
        features['subcategory'] = product.subcategory
        features['base_cost'] = product.base_cost
        features['min_price'] = product.min_price
        features['max_price'] = product.max_price
        features['current_price'] = product.current_price
        features['price_elasticity'] = elasticity
        
        # Add competitor features
        for key, value in comp_stats.items():
            features[key] = value
            
        # Add time-based features
        time_features = features['date'].apply(self.extract_time_features)
        time_features_df = pd.DataFrame(time_features.tolist(), index=features.index)
        features = pd.concat([features, time_features_df], axis=1)
        
        # Add market factors (if available)
        market_data = self.get_market_factors(start_date=start_date, end_date=end_date, 
                                             category=product.category)
        
        if not market_data.empty:
            # Pivot the market factors to get one column per factor
            market_pivot = market_data.pivot_table(
                index='date', 
                columns='factor_name', 
                values='factor_value',
                aggfunc='mean'
            ).reset_index()
            
            # Rename columns to avoid conflicts
            market_pivot.columns = [f'market_{col}' if col != 'date' else col for col in market_pivot.columns]
            
            # Merge with features
            features = pd.merge(features, market_pivot, on='date', how='left')
            
            # Forward fill missing values (use the most recent market factor value)
            for col in market_pivot.columns:
                if col != 'date':
                    features[col] = features[col].fillna(method='ffill')
        
        # Merge historical sales data
        if not sales_data.empty:
            # Aggregate sales by date
            daily_sales = sales_data.groupby('date').agg({
                'quantity': 'sum',
                'price': 'mean',
                'total_revenue': 'sum'
            }).reset_index()
            
            # Rename columns to clearly indicate they are historical
            daily_sales.columns = ['date', 'historical_quantity', 'historical_price', 'historical_revenue']
            
            # Merge with features
            features = pd.merge(features, daily_sales, on='date', how='left')
            
            # Calculate moving averages and other time series features
            for window in [7, 14, 30]:
                # Ensure we're working with a datetime index for time series operations
                temp_df = features.set_index('date')
                
                # Create moving averages
                if 'historical_quantity' in temp_df.columns:
                    temp_df[f'quantity_ma_{window}d'] = temp_df['historical_quantity'].rolling(window=window).mean()
                
                if 'historical_price' in temp_df.columns:
                    temp_df[f'price_ma_{window}d'] = temp_df['historical_price'].rolling(window=window).mean()
                
                if 'historical_revenue' in temp_df.columns:
                    temp_df[f'revenue_ma_{window}d'] = temp_df['historical_revenue'].rolling(window=window).mean()
                
                # Reset index to get date back as a column
                temp_df = temp_df.reset_index()
                
                # Update only the new columns in the original features DataFrame
                for col in [f'quantity_ma_{window}d', f'price_ma_{window}d', f'revenue_ma_{window}d']:
                    if col in temp_df.columns:
                        features[col] = temp_df[col]
        
        # Split into historical and forecast periods
        historical_features = features[features['date'] <= end_date].copy()
        forecast_features = features[features['date'] > end_date].copy()
        
        # For the forecast period, we need to fill in price
        # For simplicity, we'll use the most recent price, but this could be adjusted
        if 'historical_price' in historical_features.columns:
            price_series = historical_features.loc[
                historical_features['historical_price'].notna(),
                'historical_price'
            ]

            if price_series.empty:
                logger.warning(f"No historical prices available for product {product_id}; setting most_recent_price = NaN")
                most_recent_price = np.nan
            else:
                most_recent_price = price_series.iloc[-1]

            forecast_features['historical_price'] = most_recent_price
        
        # Forward fill any missing values in the forecast features
        forecast_features = forecast_features.fillna(method='ffill')
        
        # Combine historical and forecast features
        final_features = pd.concat([historical_features, forecast_features], axis=0)
        
        # Fill any remaining NaN values with appropriate defaults
        final_features = final_features.fillna(0)
        
        return final_features
        
    def generate_all_product_features(self, top_n=None, history_days=90, forecast_days=30):
        """
        Generate features for all products or top N products.
        
        Args:
            top_n (int, optional): Limit to top N products by sales volume
            history_days (int): Number of days of history to include
            forecast_days (int): Number of days to forecast
            
        Returns:
            DataFrame: Feature DataFrame for all products
        """
        if top_n:
            # Get top N products by sales volume
            end_date = datetime.utcnow()
            start_date = end_date - timedelta(days=history_days)
            
            top_products = self.session.query(
                Sale.product_id,
                func.sum(Sale.quantity).label('total_quantity')
            ).filter(
                Sale.date >= start_date,
                Sale.date <= end_date
            ).group_by(
                Sale.product_id
            ).order_by(
                desc('total_quantity')
            ).limit(top_n).all()
            
            product_ids = [p[0] for p in top_products]
        else:
            # Get all product IDs
            product_ids = [p[0] for p in self.session.query(Product.product_id).all()]
        
        all_features = []
        
        for product_id in product_ids:
            features = self.generate_product_features(
                product_id=product_id,
                history_days=history_days,
                forecast_days=forecast_days
            )
            
            if features is not None:
                all_features.append(features)
        
        if not all_features:
            logger.warning("No features generated for any products")
            return None
            
        # Combine all product features
        combined_features = pd.concat(all_features, axis=0, ignore_index=True)
        
        return combined_features
