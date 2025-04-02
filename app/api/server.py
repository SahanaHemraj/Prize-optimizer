"""
API server for the price optimization system.
"""
import os
from datetime import datetime
import logging
from flask import Flask, request, jsonify
from flask_restful import Api, Resource
from dotenv import load_dotenv
from sqlalchemy.exc import SQLAlchemyError

from app.data.database import Session, init_db
from app.data.schema import Product, Sale, CompetitorPrice, PriceRecommendation
from app.models.optimizer import PriceOptimizer
from app.models.trainer import ModelTrainer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Create Flask app
app = Flask(__name__)
api = Api(app)

# API configuration
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "5000"))

# Initialize services
optimizer = PriceOptimizer()
trainer = ModelTrainer()

# API Resources
class ProductResource(Resource):
    """Resource for product-related endpoints."""
    
    def get(self, product_id=None):
        """Get one or all products."""
        session = Session()
        try:
            if product_id:
                # Get one product
                product = session.query(Product).filter(Product.product_id == product_id).first()
                if not product:
                    return {"error": f"Product {product_id} not found"}, 404
                    
                return {
                    "product_id": product.product_id,
                    "name": product.name,
                    "category": product.category,
                    "subcategory": product.subcategory,
                    "base_cost": product.base_cost,
                    "min_price": product.min_price,
                    "max_price": product.max_price,
                    "current_price": product.current_price,
                    "created_at": product.created_at.isoformat(),
                    "updated_at": product.updated_at.isoformat()
                }
            else:
                # Get all products
                products = session.query(Product).all()
                result = []
                for product in products:
                    result.append({
                        "product_id": product.product_id,
                        "name": product.name,
                        "category": product.category,
                        "current_price": product.current_price
                    })
                return result
        except SQLAlchemyError as e:
            logger.error(f"Database error: {e}")
            return {"error": "Database error"}, 500
        finally:
            session.close()
    
    def post(self):
        """Create a new product."""
        session = Session()
        try:
            data = request.get_json()
            
            # Validate required fields
            required_fields = ['product_id', 'name', 'category', 'base_cost', 'min_price', 'max_price', 'current_price']
            for field in required_fields:
                if field not in data:
                    return {"error": f"Missing required field: {field}"}, 400
                    
            # Check if product already exists
            existing = session.query(Product).filter(Product.product_id == data['product_id']).first()
            if existing:
                return {"error": f"Product with ID {data['product_id']} already exists"}, 409
                
            # Create product
            product = Product(
                product_id=data['product_id'],
                name=data['name'],
                category=data['category'],
                subcategory=data.get('subcategory'),
                base_cost=data['base_cost'],
                min_price=data['min_price'],
                max_price=data['max_price'],
                current_price=data['current_price'],
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow()
            )
            
            session.add(product)
            session.commit()
            
            return {
                "message": "Product created successfully",
                "product_id": product.product_id
            }, 201
            
        except SQLAlchemyError as e:
            session.rollback()
            logger.error(f"Database error: {e}")
            return {"error": "Database error"}, 500
        finally:
            session.close()
    
    def put(self, product_id):
        """Update a product."""
        session = Session()
        try:
            data = request.get_json()
            
            # Find product
            product = session.query(Product).filter(Product.product_id == product_id).first()
            if not product:
                return {"error": f"Product {product_id} not found"}, 404
                
            # Update fields
            if 'name' in data:
                product.name = data['name']
            if 'category' in data:
                product.category = data['category']
            if 'subcategory' in data:
                product.subcategory = data['subcategory']
            if 'base_cost' in data:
                product.base_cost = data['base_cost']
            if 'min_price' in data:
                product.min_price = data['min_price']
            if 'max_price' in data:
                product.max_price = data['max_price']
            if 'current_price' in data:
                product.current_price = data['current_price']
                
            product.updated_at = datetime.utcnow()
            
            session.commit()
            
            return {"message": "Product updated successfully"}
            
        except SQLAlchemyError as e:
            session.rollback()
            logger.error(f"Database error: {e}")
            return {"error": "Database error"}, 500
        finally:
            session.close()

class OptimizationResource(Resource):
    """Resource for price optimization endpoints."""
    
    def get(self, product_id):
        """Get optimization history for a product."""
        try:
            history = optimizer.get_recommendation_history(product_id)
            
            # Format timestamps for JSON
            for rec in history:
                rec['created_at'] = rec['created_at'].isoformat()
                if rec['applied_at']:
                    rec['applied_at'] = rec['applied_at'].isoformat()
                    
            return history
            
        except Exception as e:
            logger.error(f"Error retrieving optimization history: {e}")
            return {"error": "Failed to retrieve optimization history"}, 500
    
    def post(self, product_id=None):
        """Run price optimization for a product or all products."""
        try:
            if product_id:
                # Optimize a single product
                result = optimizer.optimize_price(product_id)
                if not result:
                    return {"error": f"Failed to optimize price for product {product_id}"}, 500
                    
                return result
            else:
                # Optimize all or filtered products
                data = request.get_json() or {}
                top_n = data.get('top_n')
                category = data.get('category')
                
                results = optimizer.optimize_all_prices(top_n=top_n, category=category)
                
                if not results:
                    return {"warning": "No products optimized"}, 200
                    
                return results
                
        except Exception as e:
            logger.error(f"Error in price optimization: {e}")
            return {"error": "Price optimization failed"}, 500

class RecommendationResource(Resource):
    """Resource for managing price recommendations."""
    
    def get(self, recommendation_id=None):
        """Get a specific recommendation or all recent recommendations."""
        session = Session()
        try:
            if recommendation_id:
                # Get specific recommendation
                rec = session.query(PriceRecommendation).filter(
                    PriceRecommendation.id == recommendation_id
                ).first()
                
                if not rec:
                    return {"error": f"Recommendation {recommendation_id} not found"}, 404
                    
                return {
                    "id": rec.id,
                    "product_id": rec.product_id,
                    "recommended_price": rec.recommended_price,
                    "expected_demand": rec.expected_demand,
                    "expected_revenue": rec.expected_revenue,
                    "confidence_score": rec.confidence_score,
                    "created_at": rec.created_at.isoformat(),
                    "is_applied": rec.is_applied,
                    "applied_at": rec.applied_at.isoformat() if rec.applied_at else None
                }
            else:
                # Get recent recommendations
                limit = request.args.get('limit', default=50, type=int)
                
                recs = session.query(PriceRecommendation).order_by(
                    PriceRecommendation.created_at.desc()
                ).limit(limit).all()
                
                result = []
                for rec in recs:
                    result.append({
                        "id": rec.id,
                        "product_id": rec.product_id,
                        "recommended_price": rec.recommended_price,
                        "expected_revenue": rec.expected_revenue,
                        "confidence_score": rec.confidence_score,
                        "created_at": rec.created_at.isoformat(),
                        "is_applied": rec.is_applied
                    })
                    
                return result
                
        except SQLAlchemyError as e:
            logger.error(f"Database error: {e}")
            return {"error": "Database error"}, 500
        finally:
            session.close()
    
    def post(self, recommendation_id):
        """Apply a recommendation."""
        try:
            success = optimizer.apply_recommendation(recommendation_id)
            
            if success:
                return {"message": f"Recommendation {recommendation_id} applied successfully"}
            else:
                return {"error": f"Failed to apply recommendation {recommendation_id}"}, 500
                
        except Exception as e:
            logger.error(f"Error applying recommendation: {e}")
            return {"error": "Failed to apply recommendation"}, 500

class TrainingResource(Resource):
    """Resource for model training endpoints."""
    
    def post(self):
        """Trigger model training."""
        try:
            data = request.get_json() or {}
            product_id = data.get('product_id')  # Optional specific product
            
            # Train demand forecast model
            demand_result = trainer.train_demand_forecast_model(product_id=product_id)
            
            # Train price optimization model
            price_result = trainer.train_price_optimization_model(product_id=product_id)
            
            return {
                "message": "Model training completed",
                "demand_models_trained": len(demand_result.get('models', {})) if demand_result else 0,
                "price_models_trained": len(price_result.get('models', {})) if price_result else 0
            }
            
        except Exception as e:
            logger.error(f"Error in model training: {e}")
            return {"error": "Model training failed"}, 500

class SalesDataResource(Resource):
    """Resource for sales data endpoints."""
    
    def post(self):
        """Add new sales data."""
        session = Session()
        try:
            data = request.get_json()
            
            # Validate required fields
            required_fields = ['product_id', 'date', 'quantity', 'price']
            for field in required_fields:
                if field not in data:
                    return {"error": f"Missing required field: {field}"}, 400
                    
            # Convert date string to datetime
            try:
                sale_date = datetime.fromisoformat(data['date'].replace('Z', '+00:00'))
            except ValueError:
                return {"error": "Invalid date format"}, 400
                
            # Calculate total revenue if not provided
            total_revenue = data.get('total_revenue')
            if total_revenue is None:
                total_revenue = data['price'] * data['quantity']
                
            # Create sale record
            sale = Sale(
                product_id=data['product_id'],
                date=sale_date,
                quantity=data['quantity'],
                price=data['price'],
                total_revenue=total_revenue,
                promotion_id=data.get('promotion_id'),
                store_id=data.get('store_id')
            )
            
            session.add(sale)
            session.commit()
            
            return {
                "message": "Sales data added successfully",
                "sale_id": sale.sale_id
            }, 201
            
        except SQLAlchemyError as e:
            session.rollback()
            logger.error(f"Database error: {e}")
            return {"error": "Database error"}, 500
        finally:
            session.close()

class CompetitorDataResource(Resource):
    """Resource for competitor price data endpoints."""
    
    def post(self):
        """Add new competitor price data."""
        session = Session()
        try:
            data = request.get_json()
            
            # Validate required fields
            required_fields = ['product_id', 'competitor_name', 'price']
            for field in required_fields:
                if field not in data:
                    return {"error": f"Missing required field: {field}"}, 400
                    
            # Convert date_observed string to datetime if provided
            date_observed = None
            if 'date_observed' in data:
                try:
                    date_observed = datetime.fromisoformat(data['date_observed'].replace('Z', '+00:00'))
                except ValueError:
                    return {"error": "Invalid date format"}, 400
            else:
                date_observed = datetime.utcnow()
                
            # Create competitor price record
            comp_price = CompetitorPrice(
                product_id=data['product_id'],
                competitor_name=data['competitor_name'],
                price=data['price'],
                date_observed=date_observed,
                is_on_sale=data.get('is_on_sale', False),
                url=data.get('url')
            )
            
            session.add(comp_price)
            session.commit()
            
            return {
                "message": "Competitor price data added successfully",
                "id": comp_price.id
            }, 201
            
        except SQLAlchemyError as e:
            session.rollback()
            logger.error(f"Database error: {e}")
            return {"error": "Database error"}, 500
        finally:
            session.close()

# Register API resources
api.add_resource(ProductResource, '/products', '/products/<string:product_id>')
api.add_resource(OptimizationResource, '/optimize', '/optimize/<string:product_id>')
api.add_resource(RecommendationResource, '/recommendations', '/recommendations/<int:recommendation_id>')
api.add_resource(TrainingResource, '/train')
api.add_resource(SalesDataResource, '/sales')
api.add_resource(CompetitorDataResource, '/competitor-prices')

# Root endpoint for API health check
@app.route('/')
def index():
    return {
        "status": "ok",
        "message": "Price Optimization API is running",
        "version": os.getenv("MODEL_VERSION", "1.0.0")
    }

def main():
    """Main function to run the API server."""
    # Initialize the database
    init_db()
    
    # Run the Flask app
    app.run(host=API_HOST, port=API_PORT)

if __name__ == "__main__":
    main() 