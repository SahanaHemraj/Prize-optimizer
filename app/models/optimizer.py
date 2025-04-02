"""
Price optimization module for generating optimal pricing recommendations.
"""
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import json
from scipy.optimize import minimize_scalar
from sqlalchemy.exc import SQLAlchemyError

from app.data.database import Session
from app.data.schema import Product, PriceRecommendation
from app.utils.feature_engineering import FeatureEngineer
from app.models.trainer import ModelTrainer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class PriceOptimizer:
    """
    Class for optimizing product prices using trained models.
    """
    
    def __init__(self):
        """Initialize the price optimizer."""
        self.session = Session()
        self.feature_engineer = FeatureEngineer()
        self.model_trainer = ModelTrainer()
        self.model_version = os.getenv("MODEL_VERSION", "1.0.0")
        
    def __del__(self):
        """Close the session when the object is destroyed."""
        if hasattr(self, 'session'):
            self.session.close()
    
    def load_models(self, product_id):
        """
        Load the necessary models for price optimization.
        
        Args:
            product_id (str): Product ID
            
        Returns:
            tuple: (demand_model, price_model) or None if models can't be loaded
        """
        # Load the demand forecasting model
        demand_model = self.model_trainer.load_model(product_id, 'demand_forecast')
        if not demand_model:
            logger.warning(f"Could not load demand forecast model for product {product_id}")
            
        # Load the price optimization model
        price_model = self.model_trainer.load_model(product_id, 'price_optimization')
        if not price_model:
            logger.warning(f"Could not load price optimization model for product {product_id}")
            
        return demand_model, price_model
    
    def predict_demand(self, product_id, price, date, demand_model, features=None):
        """
        Predict demand for a product at a given price on a given date.
        
        Args:
            product_id (str): Product ID
            price (float): Price to test
            date (datetime): Date for prediction
            demand_model (dict): Loaded demand model
            features (DataFrame, optional): Pre-generated features
            
        Returns:
            float: Predicted demand
        """
        if demand_model is None:
            logger.warning(f"No demand model available for product {product_id}")
            return None
            
        # If features not provided, generate them
        if features is None:
            features = self.feature_engineer.generate_product_features(
                product_id=product_id,
                history_days=90,
                forecast_days=30
            )
            
            if features is None:
                logger.warning(f"Could not generate features for product {product_id}")
                return None
        
        # Find the row for the specified date
        date_row = features[features['date'] == date]
        if date_row.empty:
            logger.warning(f"No feature data for product {product_id} on date {date}")
            return None
            
        # Create a copy of the features for prediction
        pred_features = date_row.copy()
        
        # Set the price for prediction
        pred_features['current_price'] = price
        pred_features['historical_price'] = price
        
        # Make prediction based on model type
        if demand_model['model_type'] == 'prophet':
            prophet_model = demand_model['model']
            future_df = demand_model['future_df'].copy()
            
            # Find the closest date in the future DataFrame
            closest_date_idx = (future_df['ds'] - date).abs().idxmin()
            
            # Update the price regressor if it exists
            if 'price' in future_df.columns:
                future_df.loc[closest_date_idx, 'price'] = price
                
            # Predict with updated future DataFrame
            forecast = prophet_model.predict(future_df)
            
            # Get prediction for our date
            pred_demand = forecast.loc[closest_date_idx, 'yhat']
            
        else:  # scikit-learn-like models
            model = demand_model['model']
            feature_names = demand_model.get('feature_names', None)
            
            if feature_names:
                # Use only the features the model was trained on
                X = pred_features[feature_names]
            else:
                # Drop non-feature columns
                X = pred_features.drop(['date', 'historical_quantity', 'historical_revenue'], axis=1, errors='ignore')
                
            # Make prediction
            pred_demand = model.predict(X)[0]
        
        # Ensure prediction is positive
        pred_demand = max(0, pred_demand)
        
        return pred_demand
    
    def optimize_price(self, product_id, date=None):
        """
        Find the optimal price for a product that maximizes revenue.
        
        Args:
            product_id (str): Product ID
            date (datetime, optional): Date for optimization, defaults to current date
            
        Returns:
            dict: Optimization results
        """
        if date is None:
            date = datetime.utcnow()
            
        logger.info(f"Optimizing price for product {product_id} on {date}")
        
        # Load models
        demand_model, price_model = self.load_models(product_id)
        if demand_model is None and price_model is None:
            logger.error(f"No models available for product {product_id}")
            return None
            
        # Use the best available model (price optimization model preferred)
        model_to_use = price_model if price_model is not None else demand_model
        if model_to_use is None:
            logger.error(f"No usable model for product {product_id}")
            return None
            
        # Get product information
        product = self.session.query(Product).filter(Product.product_id == product_id).first()
        if not product:
            logger.error(f"Product {product_id} not found in database")
            return None
            
        # Get the valid price range
        min_price = product.min_price
        max_price = product.max_price
        current_price = product.current_price
        base_cost = product.base_cost
        
        # Generate features for prediction
        features = self.feature_engineer.generate_product_features(
            product_id=product_id,
            history_days=90,
            forecast_days=30
        )
        
        if features is None:
            logger.warning(f"Could not generate features for product {product_id}")
            return None
        
        # Define the objective function to maximize revenue
        def revenue_function(price):
            # Predict demand at this price
            demand = self.predict_demand(product_id, price, date, model_to_use, features)
            
            if demand is None:
                return 0
                
            # Calculate revenue (price - cost) * demand
            profit = (price - base_cost) * demand
            
            # We want to maximize profit, so return negative for minimization
            return -profit
        
        # Find optimal price using bounded optimization
        try:
            result = minimize_scalar(
                revenue_function,
                bounds=(min_price, max_price),
                method='bounded'
            )
            
            optimal_price = result.x
            expected_demand = self.predict_demand(product_id, optimal_price, date, model_to_use, features)
            expected_revenue = optimal_price * expected_demand
            expected_profit = (optimal_price - base_cost) * expected_demand
            
            # Calculate metrics for current price as comparison
            current_demand = self.predict_demand(product_id, current_price, date, model_to_use, features)
            current_revenue = current_price * current_demand
            current_profit = (current_price - base_cost) * current_demand
            
            # Calculate percentage changes
            price_change_pct = ((optimal_price - current_price) / current_price) * 100
            revenue_change_pct = ((expected_revenue - current_revenue) / current_revenue) * 100 if current_revenue > 0 else 0
            profit_change_pct = ((expected_profit - current_profit) / current_profit) * 100 if current_profit > 0 else 0
            
            # Confidence score (simplified version)
            # In a real system, this would be based on model uncertainty
            confidence_score = min(0.9, model_to_use.get('metrics', {}).get('r2', 0.5))
            
            optimization_result = {
                'product_id': product_id,
                'optimal_price': optimal_price,
                'current_price': current_price,
                'price_change': optimal_price - current_price,
                'price_change_percent': price_change_pct,
                'expected_demand': expected_demand,
                'expected_revenue': expected_revenue,
                'expected_profit': expected_profit,
                'current_demand': current_demand,
                'current_revenue': current_revenue,
                'current_profit': current_profit,
                'revenue_change_percent': revenue_change_pct,
                'profit_change_percent': profit_change_pct,
                'confidence_score': confidence_score,
                'optimization_date': date,
                'model_version': self.model_version,
                'model_type': model_to_use.get('model_type', 'unknown')
            }
            
            logger.info(f"Optimal price for product {product_id}: ${optimal_price:.2f} (current: ${current_price:.2f}, change: {price_change_pct:.1f}%)")
            logger.info(f"Expected revenue: ${expected_revenue:.2f} (change: {revenue_change_pct:.1f}%)")
            
            # Save recommendation to database
            self.save_recommendation(
                product_id=product_id,
                recommended_price=optimal_price,
                expected_demand=expected_demand,
                expected_revenue=expected_revenue,
                confidence_score=confidence_score
            )
            
            return optimization_result
            
        except Exception as e:
            logger.error(f"Error optimizing price for product {product_id}: {e}")
            return None
    
    def save_recommendation(self, product_id, recommended_price, expected_demand, expected_revenue, confidence_score):
        """
        Save a price recommendation to the database.
        
        Args:
            product_id (str): Product ID
            recommended_price (float): Recommended price
            expected_demand (float): Expected demand at recommended price
            expected_revenue (float): Expected revenue at recommended price
            confidence_score (float): Confidence score for the recommendation
        """
        try:
            recommendation = PriceRecommendation(
                product_id=product_id,
                recommended_price=recommended_price,
                expected_demand=expected_demand,
                expected_revenue=expected_revenue,
                confidence_score=confidence_score,
                model_version=self.model_version,
                created_at=datetime.utcnow(),
                is_applied=False
            )
            self.session.add(recommendation)
            self.session.commit()
            logger.info(f"Saved price recommendation for product {product_id}")
        except SQLAlchemyError as e:
            self.session.rollback()
            logger.error(f"Database error when saving recommendation: {e}")
    
    def apply_recommendation(self, recommendation_id):
        """
        Apply a price recommendation by updating the product's current price.
        
        Args:
            recommendation_id (int): ID of the recommendation to apply
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            # Get the recommendation
            recommendation = self.session.query(PriceRecommendation).filter(
                PriceRecommendation.id == recommendation_id
            ).first()
            
            if not recommendation:
                logger.error(f"Recommendation {recommendation_id} not found")
                return False
                
            if recommendation.is_applied:
                logger.warning(f"Recommendation {recommendation_id} has already been applied")
                return True
                
            # Get the product
            product = self.session.query(Product).filter(
                Product.product_id == recommendation.product_id
            ).first()
            
            if not product:
                logger.error(f"Product {recommendation.product_id} not found")
                return False
                
            # Update the product price
            product.current_price = recommendation.recommended_price
            product.updated_at = datetime.utcnow()
            
            # Mark recommendation as applied
            recommendation.is_applied = True
            recommendation.applied_at = datetime.utcnow()
            
            self.session.commit()
            logger.info(f"Applied price recommendation {recommendation_id} for product {product.product_id}")
            return True
            
        except SQLAlchemyError as e:
            self.session.rollback()
            logger.error(f"Database error when applying recommendation: {e}")
            return False
    
    def optimize_all_prices(self, top_n=None, category=None):
        """
        Optimize prices for multiple products.
        
        Args:
            top_n (int, optional): Limit to top N products by sales volume
            category (str, optional): Limit to products in a specific category
            
        Returns:
            list: List of optimization results
        """
        # Query products to optimize
        query = self.session.query(Product)
        
        if category:
            query = query.filter(Product.category == category)
            
        if top_n:
            products = query.limit(top_n).all()
        else:
            products = query.all()
            
        if not products:
            logger.warning(f"No products found for optimization")
            return []
            
        # Optimize price for each product
        results = []
        for product in products:
            result = self.optimize_price(product.product_id)
            if result:
                results.append(result)
                
        logger.info(f"Optimized prices for {len(results)} products")
        return results
    
    def get_recommendation_history(self, product_id, limit=10):
        """
        Get historical price recommendations for a product.
        
        Args:
            product_id (str): Product ID
            limit (int): Maximum number of recommendations to return
            
        Returns:
            list: List of price recommendations
        """
        try:
            recommendations = self.session.query(PriceRecommendation).filter(
                PriceRecommendation.product_id == product_id
            ).order_by(
                PriceRecommendation.created_at.desc()
            ).limit(limit).all()
            
            # Convert to list of dictionaries
            history = []
            for rec in recommendations:
                history.append({
                    'id': rec.id,
                    'product_id': rec.product_id,
                    'recommended_price': rec.recommended_price,
                    'expected_demand': rec.expected_demand,
                    'expected_revenue': rec.expected_revenue,
                    'confidence_score': rec.confidence_score,
                    'created_at': rec.created_at,
                    'is_applied': rec.is_applied,
                    'applied_at': rec.applied_at
                })
                
            return history
            
        except SQLAlchemyError as e:
            logger.error(f"Database error when fetching recommendation history: {e}")
            return []

def main():
    """Main function to run price optimization."""
    optimizer = PriceOptimizer()
    
    # Optimize prices for top products
    results = optimizer.optimize_all_prices(top_n=10)
    
    if results:
        logger.info(f"Price optimization completed for {len(results)} products")
    else:
        logger.warning("No prices were optimized")

if __name__ == "__main__":
    main() 