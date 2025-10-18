"""
Model training module for the price optimization system.
"""
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import json
import pickle

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from prophet import Prophet

from dotenv import load_dotenv
from sqlalchemy.exc import SQLAlchemyError

from app.data.database import Session
from app.data.schema import ModelMetrics
from app.utils.feature_engineering import FeatureEngineer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Model directories
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

class ModelTrainer:
    """
    Class for training price optimization models.
    """
    
    def __init__(self):
        """Initialize the model trainer."""
        self.session = Session()
        self.feature_engineer = FeatureEngineer()
        self.model_version = os.getenv("MODEL_VERSION", "1.0.0")
        
    def __del__(self):
        """Close the session when the object is destroyed."""
        if hasattr(self, 'session'):
            self.session.close()
            
    def train_demand_forecast_model(self, product_id=None, history_days=90, forecast_days=30):
        """
        Train a demand forecasting model for one or all products.
        
        Args:
            product_id (str, optional): Specific product ID to train for, or None for all products
            history_days (int): Number of days of historical data to use
            forecast_days (int): Number of days to forecast
            
        Returns:
            dict: Trained models and their metrics
        """
        logger.info(f"Training demand forecast model for {'product ' + product_id if product_id else 'all products'}")
        
        # Generate features
        if product_id:
            features = self.feature_engineer.generate_product_features(
                product_id=product_id,
                history_days=history_days,
                forecast_days=forecast_days
            )
            if features is None:
                logger.error(f"Failed to generate features for product {product_id}")
                return None
                
            products_features = {product_id: features}
        else:
            # Get features for all products (or top N products)
            all_features = self.feature_engineer.generate_all_product_features(
                top_n=100,  # Limit to top 100 products by sales volume
                history_days=history_days,
                forecast_days=forecast_days
            )
            if all_features is None:
                logger.error("Failed to generate features for any products")
                return None
                
            # Split features by product
            products_features = {}
            for pid, group in all_features.groupby('product_id'):
                products_features[pid] = group
        
        # Train models for each product
        models = {}
        metrics = {}
        
        for pid, features_df in products_features.items():
            logger.info(f"Training demand forecast model for product {pid}")
            
            # Filter to historical data only (no future dates)
            historical_data = features_df[features_df['date'] <= datetime.utcnow()].copy()
            
            if 'historical_quantity' not in historical_data.columns:
                logger.warning(f"No historical quantity data available for product {pid}")
                continue
                
            # Drop rows with missing target variable
            historical_data = historical_data.dropna(subset=['historical_quantity'])
            
            if len(historical_data) < 30:  # Require at least 30 days of data
                logger.warning(f"Insufficient data for product {pid}: {len(historical_data)} days")
                continue
                
            # Prepare training data
                    # --- numeric-only feature selection (safe) ---
            # Predicting demand: target is historical_quantity (adjust if different)
            target_col = "historical_quantity"

            # Select only numeric columns from historical_data
            numeric_cols = historical_data.select_dtypes(include=["number"]).columns.tolist()

            # If the target is numeric and present in numeric_cols, remove it from X
            if target_col in numeric_cols:
                numeric_cols.remove(target_col)

            # Safety: ensure we have at least one numeric feature
            if len(numeric_cols) == 0:
                raise ValueError("No numeric features available for training. Check feature engineering output.")

            # Build X and y and fill numeric NaNs with 0 (simple fallback)
            X = historical_data[numeric_cols].fillna(0)
            y = historical_data[target_col]
            # --- end numeric-only selection ---

            
            # Try to keep track of datetime index for time series models
            dates = historical_data['date']
            
            # Use time series split for validation
            tscv = TimeSeriesSplit(n_splits=3)
            
            try:
                # Train different models and select the best one
                models_to_try = {
                    'xgboost': XGBRegressor(objective='reg:squarederror', n_estimators=100),
                    'random_forest': RandomForestRegressor(n_estimators=100),
                    'prophet': None  # Handled separately
                }
                
                best_model = None
                best_rmse = float('inf')
                best_model_name = None
                
                # Train and evaluate each model
                for model_name, model in models_to_try.items():
                    if model_name == 'prophet':
                        # Prophet requires a specific DataFrame format
                        prophet_df = pd.DataFrame({
                            'ds': dates,
                            'y': y
                        })
                        
                        # Create and fit prophet model
                        prophet_model = Prophet(
                            seasonality_mode=os.getenv("SEASONALITY_MODE", "multiplicative"),
                            daily_seasonality=True,
                            weekly_seasonality=True,
                            yearly_seasonality=True
                        )
                        
                        # Add any relevant regressors
                        if 'current_price' in X.columns:
                            prophet_df['price'] = X['current_price']
                            prophet_model.add_regressor('price')
                            
                        if 'avg_competitor_price' in X.columns and not X['avg_competitor_price'].isnull().all():
                            prophet_df['competitor_price'] = X['avg_competitor_price']
                            prophet_model.add_regressor('competitor_price')
                        
                        # Fit the model
                        prophet_model.fit(prophet_df)
                        
                        # Make predictions on the training set
                        future = prophet_model.make_future_dataframe(periods=forecast_days)
                        
                        # Add regressor values to the future dataframe
                        if 'price' in prophet_df.columns:
                            # Extend price into the future (using last known price)
                            future['price'] = X['current_price'].iloc[-1]
                            # Set historical values
                            future.loc[future['ds'].isin(prophet_df['ds']), 'price'] = prophet_df['price']
                            
                        if 'competitor_price' in prophet_df.columns:
                            # Extend competitor price into the future (using last known price)
                            future['competitor_price'] = X['avg_competitor_price'].iloc[-1]
                            # Set historical values
                            future.loc[future['ds'].isin(prophet_df['ds']), 'competitor_price'] = prophet_df['competitor_price']
                        
                        forecast = prophet_model.predict(future)
                        
                        # Calculate RMSE on the training set
                        train_preds = forecast[forecast['ds'].isin(dates)]['yhat'].values
                        train_rmse = np.sqrt(mean_squared_error(y, train_preds))
                        
                        if train_rmse < best_rmse:
                            best_rmse = train_rmse
                            best_model = prophet_model
                            best_model_name = 'prophet'
                            
                            # Store additional artifacts for prophet
                            models[pid] = {
                                'model': prophet_model,
                                'model_type': 'prophet',
                                'future_df': future,
                                'forecast': forecast
                            }
                    else:
                        # Regular sklearn-type models
                        cv_rmse = []
                        
                        for train_idx, val_idx in tscv.split(X):
                            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
                            
                            # Fit model
                            model.fit(X_train, y_train)
                            
                            # Predict and evaluate
                            val_preds = model.predict(X_val)
                            val_rmse = np.sqrt(mean_squared_error(y_val, val_preds))
                            cv_rmse.append(val_rmse)
                        
                        # Average RMSE across folds
                        avg_rmse = np.mean(cv_rmse)
                        
                        if avg_rmse < best_rmse:
                            best_rmse = avg_rmse
                            best_model = model
                            best_model_name = model_name
                            
                            # Retrain on all data
                            best_model.fit(X, y)
                            
                            # Store model
                            models[pid] = {
                                'model': best_model,
                                'model_type': model_name,
                                'feature_names': list(X.columns)
                            }
                
                # Calculate final metrics for the best model
                if best_model_name == 'prophet':
                    prophet_model = models[pid]['model']
                    forecast = models[pid]['forecast']
                    train_preds = forecast[forecast['ds'].isin(dates)]['yhat'].values
                    
                    mae = mean_absolute_error(y, train_preds)
                    rmse = np.sqrt(mean_squared_error(y, train_preds))
                    r2 = r2_score(y, train_preds)
                else:
                    train_preds = best_model.predict(X)
                    
                    mae = mean_absolute_error(y, train_preds)
                    rmse = np.sqrt(mean_squared_error(y, train_preds))
                    r2 = r2_score(y, train_preds)
                
                # Store metrics
                metrics[pid] = {
                    'model_type': best_model_name,
                    'mae': mae,
                    'rmse': rmse,
                    'r2': r2
                }
                
                logger.info(f"Trained {best_model_name} model for product {pid} with RMSE: {rmse:.2f}")
                
                # Save metrics to database
                self.save_model_metrics(
                    model_type='demand_forecast',
                    model_metrics={
                        'mae': mae,
                        'mse': rmse**2,
                        'rmse': rmse,
                        'r2': r2
                    }
                )
                
            except Exception as e:
                logger.error(f"Error training demand forecast model for product {pid}: {e}")
                continue
        
        # Save models to disk
        self.save_models(models, model_type='demand_forecast')
        
        return {'models': models, 'metrics': metrics}
    
    def train_price_optimization_model(self, product_id=None, history_days=90):
        """
        Train a price optimization model for one or all products.
        
        Args:
            product_id (str, optional): Specific product ID to train for, or None for all products
            history_days (int): Number of days of historical data to use
            
        Returns:
            dict: Trained models and their metrics
        """
        logger.info(f"Training price optimization model for {'product ' + product_id if product_id else 'all products'}")
        
        # Generate features similar to demand forecast, but we'll focus on the price-quantity relationship
        if product_id:
            features = self.feature_engineer.generate_product_features(
                product_id=product_id,
                history_days=history_days,
                forecast_days=0  # No need for future dates in price optimization
            )
            if features is None:
                logger.error(f"Failed to generate features for product {product_id}")
                return None
                
            products_features = {product_id: features}
        else:
            # Get features for all products (or top N products)
            all_features = self.feature_engineer.generate_all_product_features(
                top_n=100,  # Limit to top 100 products by sales volume
                history_days=history_days,
                forecast_days=0
            )
            if all_features is None:
                logger.error("Failed to generate features for any products")
                return None
                
            # Split features by product
            products_features = {}
            for pid, group in all_features.groupby('product_id'):
                products_features[pid] = group
        
        # Train models for each product
        models = {}
        metrics = {}
        
        for pid, features_df in products_features.items():
            logger.info(f"Training price optimization model for product {pid}")
            
            # Check if we have necessary data
            required_cols = ['historical_price', 'historical_quantity']
            if not all(col in features_df.columns for col in required_cols):
                logger.warning(f"Missing required columns for product {pid}")
                continue
                
            # Drop rows with missing target variables
            historical_data = features_df.dropna(subset=required_cols)
            
            if len(historical_data) < 30:  # Require at least 30 days of data
                logger.warning(f"Insufficient data for product {pid}: {len(historical_data)} days")
                continue
            
            # For price optimization, we model quantity as a function of price and other variables
            # --- ensure X contains ONLY numeric features (no object/category columns) ---
            # start from everything except the obvious columns we don't want
            X_all = historical_data.drop(['date', 'historical_quantity', 'historical_revenue'], axis=1, errors='ignore')

            # keep numeric dtypes only
            numeric_cols = X_all.select_dtypes(include=["number"]).columns.tolist()

            # remove the target from feature list if it sneaks in
            if 'historical_quantity' in numeric_cols:
                numeric_cols.remove('historical_quantity')

            # final feature matrix (fill missing values)
            X = X_all[numeric_cols].fillna(0)

            # debug/logging — prints shapes and the first few columns for visibility
            logger.info("Training product %s: X shape=%s, y shape=%s, numeric_cols=%s",
                        product_id if 'product_id' in locals() else 'unknown',
                        getattr(X, 'shape', None),
                        getattr(historical_data, 'shape', None) and historical_data['historical_quantity'].shape,
                        numeric_cols[:40])
            

            y = historical_data['historical_quantity']
            
            # Make sure price is included as a feature
            if 'historical_price' not in X.columns:
                logger.warning(f"No price data available for product {pid}")
                continue
                
            # Train test split
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            try:
                # Train model
                model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3)
                model.fit(X_train, y_train)
                
                # Evaluate
                test_preds = model.predict(X_test)
                mae = mean_absolute_error(y_test, test_preds)
                rmse = np.sqrt(mean_squared_error(y_test, test_preds))
                r2 = r2_score(y_test, test_preds)
                
                # Store model and metrics
                models[pid] = {
                    'model': model,
                    'model_type': 'gradient_boosting',
                    'feature_names': list(X.columns)
                }
                
                metrics[pid] = {
                    'model_type': 'gradient_boosting',
                    'mae': mae,
                    'rmse': rmse,
                    'r2': r2
                }
                
                logger.info(f"Trained price optimization model for product {pid} with RMSE: {rmse:.2f}")
                
                # Save metrics to database
                self.save_model_metrics(
                    model_type='price_optimization',
                    model_metrics={
                        'mae': mae,
                        'mse': rmse**2,
                        'rmse': rmse,
                        'r2': r2
                    }
                )
                
            except Exception as e:
                logger.error(f"Error training price optimization model for product {pid}: {e}")
                continue
        
        # Save models to disk
        self.save_models(models, model_type='price_optimization')
        
        return {'models': models, 'metrics': metrics}
    
    def save_model_metrics(self, model_type, model_metrics):
        """
        Save model metrics to the database.
        
        Args:
            model_type (str): Type of model ('demand_forecast' or 'price_optimization')
            model_metrics (dict): Dictionary of model metrics
        """
        try:
            metrics = ModelMetrics(
                model_version=self.model_version,
                model_type=model_type,
                training_date=datetime.utcnow(),
                mae=model_metrics.get('mae'),
                mse=model_metrics.get('mse'),
                rmse=model_metrics.get('rmse'),
                r2=model_metrics.get('r2'),
                additional_metrics=json.dumps(model_metrics)
            )
            self.session.add(metrics)
            self.session.commit()
            logger.info(f"Saved metrics for {model_type} model")
        except SQLAlchemyError as e:
            self.session.rollback()
            logger.error(f"Database error when saving model metrics: {e}")
    
    def save_models(self, models, model_type):
        """
        Save trained models to disk.
        
        Args:
            models (dict): Dictionary of trained models
            model_type (str): Type of model ('demand_forecast' or 'price_optimization')
        """
        # Create model directory if it doesn't exist
        model_dir = os.path.join(MODEL_DIR, model_type, self.model_version)
        os.makedirs(model_dir, exist_ok=True)
        
        for product_id, model_data in models.items():
            try:
                model_path = os.path.join(model_dir, f"{product_id}.pkl")
                with open(model_path, 'wb') as f:
                    pickle.dump(model_data, f)
                logger.info(f"Saved {model_type} model for product {product_id}")
            except Exception as e:
                logger.error(f"Error saving model for product {product_id}: {e}")
    
    def load_model(self, product_id, model_type):
        """
        Load a trained model from disk.
        
        Args:
            product_id (str): Product ID
            model_type (str): Type of model ('demand_forecast' or 'price_optimization')
            
        Returns:
            dict: Loaded model data
        """
        model_path = os.path.join(MODEL_DIR, model_type, self.model_version, f"{product_id}.pkl")
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            return model_data
        except Exception as e:
            logger.error(f"Error loading model for product {product_id}: {e}")
            return None

def main():
    """Main function to train models."""
    trainer = ModelTrainer()
    
    # Train demand forecast models
    demand_models = trainer.train_demand_forecast_model()
    if demand_models and len(demand_models['models']) > 0:
        logger.info(f"Successfully trained {len(demand_models['models'])} demand forecast models")
    else:
        logger.warning("No demand forecast models were trained")
    
    # Train price optimization models
    price_models = trainer.train_price_optimization_model()
    if price_models and len(price_models['models']) > 0:
        logger.info(f"Successfully trained {len(price_models['models'])} price optimization models")
    else:
        logger.warning("No price optimization models were trained")
    
    logger.info("Model training completed")

if __name__ == "__main__":
    main() 
