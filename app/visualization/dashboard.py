"""
Data visualization module for price optimization analytics.

This module generates charts and visualizations that can be used in a Tableau 
dashboard or other visualization tools. The generated charts are saved as image files.
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from datetime import datetime, timedelta
import logging
from sqlalchemy import func, desc

from app.data.database import Session
from app.data.schema import Product, Sale, CompetitorPrice, PriceRecommendation

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Create output directory for visualizations
VISUALIZATION_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'visualizations')
os.makedirs(VISUALIZATION_DIR, exist_ok=True)

class PricingDashboard:
    """
    Class for generating price optimization visualizations.
    """
    
    def __init__(self):
        """Initialize the dashboard."""
        self.session = Session()
        # Set up plot style
        sns.set(style="whitegrid")
        plt.rcParams["figure.figsize"] = (12, 8)
        
    def __del__(self):
        """Close the session when the object is destroyed."""
        if hasattr(self, 'session'):
            self.session.close()
    
    def plot_price_history(self, product_id, days=90):
        """
        Plot the price history for a product.
        
        Args:
            product_id (str): Product ID
            days (int): Number of days to look back
            
        Returns:
            str: Path to the saved image file
        """
        try:
            end_date = datetime.utcnow()
            start_date = end_date - timedelta(days=days)
            
            # Get sales data with prices
            sales = self.session.query(
                Sale.date,
                func.avg(Sale.price).label('price')
            ).filter(
                Sale.product_id == product_id,
                Sale.date >= start_date,
                Sale.date <= end_date
            ).group_by(
                Sale.date
            ).order_by(
                Sale.date
            ).all()
            
            # Get competitor prices
            competitor_prices = self.session.query(
                CompetitorPrice.date_observed,
                CompetitorPrice.competitor_name,
                CompetitorPrice.price
            ).filter(
                CompetitorPrice.product_id == product_id,
                CompetitorPrice.date_observed >= start_date,
                CompetitorPrice.date_observed <= end_date
            ).order_by(
                CompetitorPrice.date_observed
            ).all()
            
            # Get price recommendations
            recommendations = self.session.query(
                PriceRecommendation.created_at,
                PriceRecommendation.recommended_price,
                PriceRecommendation.is_applied
            ).filter(
                PriceRecommendation.product_id == product_id,
                PriceRecommendation.created_at >= start_date,
                PriceRecommendation.created_at <= end_date
            ).order_by(
                PriceRecommendation.created_at
            ).all()
            
            # Check if we have any data
            if not sales and not competitor_prices and not recommendations:
                logger.warning(f"No price data available for product {product_id}")
                return None
                
            # Convert to DataFrames
            sales_df = pd.DataFrame([(s.date, s.price) for s in sales], 
                                   columns=['date', 'price'])
            
            competitor_df = pd.DataFrame([(c.date_observed, c.competitor_name, c.price) 
                                        for c in competitor_prices],
                                       columns=['date', 'competitor', 'price'])
            
            rec_df = pd.DataFrame([(r.created_at, r.recommended_price, r.is_applied) 
                                 for r in recommendations],
                                columns=['date', 'price', 'is_applied'])
            
            # Create the plot
            fig, ax = plt.subplots()
            
            # Plot our price history
            if not sales_df.empty:
                ax.plot(sales_df['date'], sales_df['price'], 'b-', 
                       label='Our Price', linewidth=2)
            
            # Plot competitor prices (grouped by competitor)
            if not competitor_df.empty:
                for competitor, group in competitor_df.groupby('competitor'):
                    ax.plot(group['date'], group['price'], '--', 
                           label=f"{competitor}", alpha=0.7)
            
            # Plot recommendations
            if not rec_df.empty:
                # Applied recommendations as green dots
                applied = rec_df[rec_df['is_applied']]
                if not applied.empty:
                    ax.scatter(applied['date'], applied['price'], color='green', s=100, 
                              label='Applied Recommendations', zorder=5)
                    
                # Non-applied recommendations as yellow dots
                not_applied = rec_df[~rec_df['is_applied']]
                if not not_applied.empty:
                    ax.scatter(not_applied['date'], not_applied['price'], color='yellow', s=100, 
                              label='Pending Recommendations', zorder=5)
            
            # Get product info for title
            product = self.session.query(Product).filter(Product.product_id == product_id).first()
            if product:
                title = f"Price History for {product.name} ({product_id})"
            else:
                title = f"Price History for Product {product_id}"
                
            ax.set_title(title, fontsize=16)
            ax.set_xlabel('Date', fontsize=12)
            ax.set_ylabel('Price ($)', fontsize=12)
            
            # Format the date axis
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
            plt.xticks(rotation=45)
            
            # Add legend
            ax.legend(loc='best')
            
            # Add grid
            ax.grid(True, linestyle='--', alpha=0.7)
            
            # Adjust layout
            plt.tight_layout()
            
            # Save the figure
            filename = f"price_history_{product_id}_{datetime.utcnow().strftime('%Y%m%d')}.png"
            filepath = os.path.join(VISUALIZATION_DIR, filename)
            plt.savefig(filepath, dpi=300)
            plt.close()
            
            logger.info(f"Price history plot saved to {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Error generating price history plot: {e}")
            plt.close()
            return None
    
    def plot_demand_curve(self, product_id, days=90):
        """
        Plot the demand curve for a product.
        
        Args:
            product_id (str): Product ID
            days (int): Number of days to look back
            
        Returns:
            str: Path to the saved image file
        """
        try:
            end_date = datetime.utcnow()
            start_date = end_date - timedelta(days=days)
            
            # Get sales data with prices and quantities
            sales = self.session.query(
                Sale.date,
                Sale.price,
                Sale.quantity
            ).filter(
                Sale.product_id == product_id,
                Sale.date >= start_date,
                Sale.date <= end_date
            ).order_by(
                Sale.date
            ).all()
            
            if not sales:
                logger.warning(f"No sales data available for product {product_id}")
                return None
                
            # Convert to DataFrame
            sales_df = pd.DataFrame([(s.date, s.price, s.quantity) for s in sales], 
                                   columns=['date', 'price', 'quantity'])
            
            # Group by price and calculate average quantity
            demand_df = sales_df.groupby('price').agg({
                'quantity': 'mean'
            }).reset_index()
            
            # Sort by price
            demand_df = demand_df.sort_values('price')
            
            # Create the plot
            fig, ax = plt.subplots()
            
            # Plot demand curve
            ax.scatter(demand_df['price'], demand_df['quantity'], s=100, color='blue')
            
            # Add trendline
            if len(demand_df) > 1:
                z = np.polyfit(demand_df['price'], demand_df['quantity'], 1)
                p = np.poly1d(z)
                ax.plot(demand_df['price'], p(demand_df['price']), "r--", 
                       label=f"Trend: y={z[0]:.2f}x+{z[1]:.2f}")
                
                # Calculate elasticity 
                avg_price = demand_df['price'].mean()
                avg_quantity = demand_df['quantity'].mean()
                elasticity = z[0] * (avg_price / avg_quantity)
                
                # Add elasticity to plot
                ax.text(0.05, 0.95, f"Price Elasticity: {elasticity:.2f}", 
                       transform=ax.transAxes, fontsize=12,
                       verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
            
            # Get product info for title
            product = self.session.query(Product).filter(Product.product_id == product_id).first()
            if product:
                title = f"Demand Curve for {product.name} ({product_id})"
            else:
                title = f"Demand Curve for Product {product_id}"
                
            ax.set_title(title, fontsize=16)
            ax.set_xlabel('Price ($)', fontsize=12)
            ax.set_ylabel('Quantity Sold', fontsize=12)
            
            # Add legend
            ax.legend(loc='best')
            
            # Add grid
            ax.grid(True, linestyle='--', alpha=0.7)
            
            # Adjust layout
            plt.tight_layout()
            
            # Save the figure
            filename = f"demand_curve_{product_id}_{datetime.utcnow().strftime('%Y%m%d')}.png"
            filepath = os.path.join(VISUALIZATION_DIR, filename)
            plt.savefig(filepath, dpi=300)
            plt.close()
            
            logger.info(f"Demand curve plot saved to {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Error generating demand curve plot: {e}")
            plt.close()
            return None
    
    def plot_revenue_optimization(self, product_id):
        """
        Plot revenue optimization curve for a product.
        
        Args:
            product_id (str): Product ID
            
        Returns:
            str: Path to the saved image file
        """
        try:
            # Get product info
            product = self.session.query(Product).filter(Product.product_id == product_id).first()
            if not product:
                logger.warning(f"Product {product_id} not found")
                return None
                
            # Get latest price recommendation
            recommendation = self.session.query(PriceRecommendation).filter(
                PriceRecommendation.product_id == product_id
            ).order_by(
                PriceRecommendation.created_at.desc()
            ).first()
            
            if not recommendation:
                logger.warning(f"No price recommendations available for product {product_id}")
                return None
                
            # Create price range to simulate revenue
            min_price = product.min_price
            max_price = product.max_price
            current_price = product.current_price
            recommended_price = recommendation.recommended_price
            
            # Create price points
            price_range = np.linspace(min_price, max_price, 100)
            
            # Simple demand model (linear for illustration)
            # In a real system, this would use the actual trained model
            base_demand = recommendation.expected_demand
            elasticity = -0.8  # Default elasticity if not available
            
            # Calculate demand at each price point using a simple constant elasticity model
            # Q = Q0 * (P/P0)^elasticity
            demand = base_demand * (price_range / recommended_price) ** elasticity
            
            # Calculate revenue
            revenue = price_range * demand
            
            # Calculate profit if we have cost information
            profit = (price_range - product.base_cost) * demand
            
            # Find the index of the maximum revenue
            max_revenue_idx = np.argmax(revenue)
            max_revenue_price = price_range[max_revenue_idx]
            max_revenue = revenue[max_revenue_idx]
            
            # Find the index of the maximum profit
            max_profit_idx = np.argmax(profit)
            max_profit_price = price_range[max_profit_idx]
            max_profit = profit[max_profit_idx]
            
            # Create the plot
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 12))
            
            # Plot revenue curve
            ax1.plot(price_range, revenue, 'b-', linewidth=2)
            ax1.axvline(x=current_price, color='g', linestyle='--', label=f'Current Price: ${current_price:.2f}')
            ax1.axvline(x=recommended_price, color='r', linestyle='--', label=f'Recommended Price: ${recommended_price:.2f}')
            ax1.axvline(x=max_revenue_price, color='purple', linestyle='--', label=f'Max Revenue Price: ${max_revenue_price:.2f}')
            
            ax1.set_title(f"Revenue Optimization for {product.name} ({product_id})", fontsize=16)
            ax1.set_xlabel('Price ($)', fontsize=12)
            ax1.set_ylabel('Revenue ($)', fontsize=12)
            ax1.legend(loc='best')
            ax1.grid(True, linestyle='--', alpha=0.7)
            
            # Plot profit curve
            ax2.plot(price_range, profit, 'g-', linewidth=2)
            ax2.axvline(x=current_price, color='g', linestyle='--', label=f'Current Price: ${current_price:.2f}')
            ax2.axvline(x=recommended_price, color='r', linestyle='--', label=f'Recommended Price: ${recommended_price:.2f}')
            ax2.axvline(x=max_profit_price, color='purple', linestyle='--', label=f'Max Profit Price: ${max_profit_price:.2f}')
            
            ax2.set_title(f"Profit Optimization for {product.name} ({product_id})", fontsize=16)
            ax2.set_xlabel('Price ($)', fontsize=12)
            ax2.set_ylabel('Profit ($)', fontsize=12)
            ax2.legend(loc='best')
            ax2.grid(True, linestyle='--', alpha=0.7)
            
            # Adjust layout
            plt.tight_layout()
            
            # Save the figure
            filename = f"revenue_optimization_{product_id}_{datetime.utcnow().strftime('%Y%m%d')}.png"
            filepath = os.path.join(VISUALIZATION_DIR, filename)
            plt.savefig(filepath, dpi=300)
            plt.close()
            
            logger.info(f"Revenue optimization plot saved to {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Error generating revenue optimization plot: {e}")
            plt.close()
            return None
    
    def plot_category_performance(self, category=None, top_n=10):
        """
        Plot performance metrics by product category.
        
        Args:
            category (str, optional): Filter by specific category
            top_n (int): Number of top products to include
            
        Returns:
            str: Path to the saved image file
        """
        try:
            # Query to get total revenue by product in the last 30 days
            end_date = datetime.utcnow()
            start_date = end_date - timedelta(days=30)
            
            query = self.session.query(
                Product.product_id,
                Product.name,
                Product.category,
                func.sum(Sale.total_revenue).label('total_revenue')
            ).join(
                Sale, Product.product_id == Sale.product_id
            ).filter(
                Sale.date >= start_date,
                Sale.date <= end_date
            )
            
            if category:
                query = query.filter(Product.category == category)
                
            query = query.group_by(
                Product.product_id,
                Product.name,
                Product.category
            ).order_by(
                desc('total_revenue')
            ).limit(top_n)
            
            results = query.all()
            
            if not results:
                logger.warning(f"No sales data available for category {category}")
                return None
                
            # Convert to DataFrame
            df = pd.DataFrame([(r.product_id, r.name, r.category, r.total_revenue) for r in results],
                            columns=['product_id', 'name', 'category', 'total_revenue'])
            
            # Create the plot
            fig, ax = plt.subplots(figsize=(14, 8))
            
            # Create bar chart of revenue by product
            if category:
                # If specific category, show products within category
                ax.bar(df['name'], df['total_revenue'], color='skyblue')
                ax.set_title(f"Top {top_n} Products in {category} by Revenue (Last 30 Days)", fontsize=16)
                plt.xticks(rotation=45, ha='right')
            else:
                # If no category specified, group by category
                category_revenue = df.groupby('category')['total_revenue'].sum().sort_values(ascending=False)
                ax.bar(category_revenue.index, category_revenue.values, color='skyblue')
                ax.set_title(f"Revenue by Product Category (Last 30 Days)", fontsize=16)
                plt.xticks(rotation=45, ha='right')
            
            ax.set_xlabel('', fontsize=12)
            ax.set_ylabel('Revenue ($)', fontsize=12)
            
            # Format y-axis with commas
            ax.get_yaxis().set_major_formatter(
                plt.matplotlib.ticker.FuncFormatter(lambda x, p: format(int(x), ','))
            )
            
            # Add value labels on top of bars
            for i, v in enumerate(df['total_revenue'] if category else category_revenue.values):
                ax.text(i, v + 0.1, f"${v:,.2f}", ha='center', fontsize=10)
            
            # Add grid
            ax.grid(True, linestyle='--', alpha=0.7, axis='y')
            
            # Adjust layout
            plt.tight_layout()
            
            # Save the figure
            if category:
                filename = f"category_performance_{category}_{datetime.utcnow().strftime('%Y%m%d')}.png"
            else:
                filename = f"category_performance_{datetime.utcnow().strftime('%Y%m%d')}.png"
                
            filepath = os.path.join(VISUALIZATION_DIR, filename)
            plt.savefig(filepath, dpi=300)
            plt.close()
            
            logger.info(f"Category performance plot saved to {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Error generating category performance plot: {e}")
            plt.close()
            return None
    
    def generate_all_visualizations(self, product_ids=None, categories=None):
        """
        Generate all visualizations for specified products or categories.
        
        Args:
            product_ids (list, optional): List of product IDs
            categories (list, optional): List of categories
            
        Returns:
            dict: Paths to generated visualization files
        """
        visualization_paths = {}
        
        # If no specific products provided, get top products by revenue
        if not product_ids:
            top_products = self.session.query(
                Sale.product_id,
                func.sum(Sale.total_revenue).label('total_revenue')
            ).group_by(
                Sale.product_id
            ).order_by(
                desc('total_revenue')
            ).limit(10).all()
            
            product_ids = [p[0] for p in top_products]
        
        # Generate product-specific visualizations
        for product_id in product_ids:
            logger.info(f"Generating visualizations for product {product_id}")
            
            # Price history
            price_history = self.plot_price_history(product_id)
            if price_history:
                visualization_paths[f"price_history_{product_id}"] = price_history
                
            # Demand curve
            demand_curve = self.plot_demand_curve(product_id)
            if demand_curve:
                visualization_paths[f"demand_curve_{product_id}"] = demand_curve
                
            # Revenue optimization
            revenue_opt = self.plot_revenue_optimization(product_id)
            if revenue_opt:
                visualization_paths[f"revenue_optimization_{product_id}"] = revenue_opt
        
        # Generate category visualizations
        if not categories:
            # Get all categories
            categories = [c[0] for c in self.session.query(Product.category).distinct().all()]
            
        for category in categories:
            logger.info(f"Generating visualizations for category {category}")
            
            category_perf = self.plot_category_performance(category=category)
            if category_perf:
                visualization_paths[f"category_performance_{category}"] = category_perf
        
        # Overall category performance
        overall_perf = self.plot_category_performance()
        if overall_perf:
            visualization_paths["overall_category_performance"] = overall_perf
        
        logger.info(f"Generated {len(visualization_paths)} visualizations")
        return visualization_paths

def main():
    """Main function to generate visualizations."""
    dashboard = PricingDashboard()
    
    # Generate all visualizations for top products
    visualizations = dashboard.generate_all_visualizations()
    
    if visualizations:
        logger.info(f"Successfully generated {len(visualizations)} visualizations")
        for name, path in visualizations.items():
            logger.info(f"{name}: {path}")
    else:
        logger.warning("No visualizations were generated")

if __name__ == "__main__":
    main() 