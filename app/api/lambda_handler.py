"""
AWS Lambda handler for automated price optimization.
"""
import os
import json
import logging
from datetime import datetime
import boto3
from dotenv import load_dotenv

# Set up logging
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Import necessary modules - in Lambda we need to ensure these are in the deployment package
try:
    from app.data.database import init_db, Session
    from app.models.optimizer import PriceOptimizer
    from app.data.schema import Product, PriceRecommendation
except ImportError as e:
    logger.error(f"Import error: {e}")
    raise

# Load environment variables
load_dotenv()

# Initialize services
optimizer = None
session = None

def init():
    """Initialize database and services."""
    global optimizer, session
    
    logger.info("Initializing database connection")
    init_db()
    session = Session()
    
    logger.info("Initializing price optimizer")
    optimizer = PriceOptimizer()

def optimize_prices(event):
    """
    Optimize prices based on the event parameters.
    
    Args:
        event (dict): Lambda event containing optimization parameters
        
    Returns:
        dict: Optimization results
    """
    # Extract parameters from event
    params = event.get('parameters', {})
    category = params.get('category')
    top_n = params.get('top_n')
    auto_apply = params.get('auto_apply', False)
    confidence_threshold = params.get('confidence_threshold', 0.7)
    
    logger.info(f"Running price optimization for category={category}, top_n={top_n}, auto_apply={auto_apply}")
    
    # Optimize prices
    results = optimizer.optimize_all_prices(top_n=top_n, category=category)
    
    # Auto-apply recommendations if requested
    applied_count = 0
    if auto_apply and results:
        # Get the most recent recommendations for optimized products
        product_ids = [result['product_id'] for result in results]
        
        for product_id in product_ids:
            # Get the latest recommendation for this product
            recommendations = optimizer.get_recommendation_history(product_id, limit=1)
            
            if recommendations and recommendations[0]['confidence_score'] >= confidence_threshold:
                # Apply the recommendation
                if optimizer.apply_recommendation(recommendations[0]['id']):
                    applied_count += 1
    
    return {
        'total_optimized': len(results),
        'auto_applied': applied_count,
        'results': results
    }

def send_notifications(results, event):
    """
    Send notifications about price changes.
    
    Args:
        results (dict): Optimization results
        event (dict): Lambda event
    """
    # Extract notification parameters
    notification_params = event.get('notification', {})
    send_email = notification_params.get('email', False)
    send_sns = notification_params.get('sns', False)
    topic_arn = notification_params.get('topic_arn')
    email_recipients = notification_params.get('email_recipients', [])
    
    if not (send_email or send_sns) or not results.get('results'):
        return
        
    # Create notification message
    timestamp = datetime.utcnow().isoformat()
    message = f"Price Optimization Report - {timestamp}\n\n"
    message += f"Total products optimized: {results['total_optimized']}\n"
    message += f"Recommendations auto-applied: {results['auto_applied']}\n\n"
    
    # Add details of significant price changes (more than 5%)
    significant_changes = []
    for result in results.get('results', []):
        if abs(result.get('price_change_percent', 0)) >= 5:
            significant_changes.append(
                f"Product {result['product_id']}: " +
                f"${result['current_price']:.2f} -> ${result['optimal_price']:.2f} " +
                f"({result['price_change_percent']:+.1f}%), " +
                f"Expected revenue change: {result['revenue_change_percent']:+.1f}%"
            )
    
    if significant_changes:
        message += "Significant price changes:\n"
        message += "\n".join(significant_changes)
    
    # Send via SNS if configured
    if send_sns and topic_arn:
        try:
            sns = boto3.client('sns')
            sns.publish(
                TopicArn=topic_arn,
                Subject="Price Optimization Report",
                Message=message
            )
            logger.info(f"Sent SNS notification to {topic_arn}")
        except Exception as e:
            logger.error(f"Error sending SNS notification: {e}")
    
    # Send via SES if configured
    if send_email and email_recipients:
        try:
            ses = boto3.client('ses', region_name=os.getenv('AWS_REGION', 'us-east-1'))
            
            ses.send_email(
                Source=os.getenv('EMAIL_SENDER', 'price-optimizer@example.com'),
                Destination={
                    'ToAddresses': email_recipients
                },
                Message={
                    'Subject': {
                        'Data': 'Price Optimization Report'
                    },
                    'Body': {
                        'Text': {
                            'Data': message
                        }
                    }
                }
            )
            logger.info(f"Sent email notification to {', '.join(email_recipients)}")
        except Exception as e:
            logger.error(f"Error sending email notification: {e}")

def lambda_handler(event, context):
    """
    AWS Lambda handler function.
    
    Args:
        event (dict): Lambda event
        context (object): Lambda context
        
    Returns:
        dict: Response
    """
    logger.info(f"Received event: {json.dumps(event)}")
    
    try:
        # Initialize if needed
        if optimizer is None or session is None:
            init()
        
        # Handle different event types
        event_type = event.get('type', 'optimize')
        
        if event_type == 'optimize':
            # Run price optimization
            results = optimize_prices(event)
            
            # Send notifications if configured
            send_notifications(results, event)
            
            return {
                'statusCode': 200,
                'body': json.dumps({
                    'message': 'Price optimization completed successfully',
                    'results': results
                })
            }
            
        elif event_type == 'apply_recommendation':
            # Apply a specific recommendation
            recommendation_id = event.get('recommendation_id')
            if not recommendation_id:
                return {
                    'statusCode': 400,
                    'body': json.dumps({
                        'message': 'Missing recommendation_id parameter'
                    })
                }
                
            success = optimizer.apply_recommendation(recommendation_id)
            
            return {
                'statusCode': 200 if success else 500,
                'body': json.dumps({
                    'message': f"Recommendation {recommendation_id} {'applied successfully' if success else 'failed to apply'}"
                })
            }
            
        else:
            return {
                'statusCode': 400,
                'body': json.dumps({
                    'message': f'Unknown event type: {event_type}'
                })
            }
            
    except Exception as e:
        logger.error(f"Error processing Lambda event: {e}")
        return {
            'statusCode': 500,
            'body': json.dumps({
                'message': f'Error processing Lambda event: {str(e)}'
            })
        }
    finally:
        # Clean up resources
        if session:
            session.close()

# For local testing
if __name__ == "__main__":
    test_event = {
        'type': 'optimize',
        'parameters': {
            'top_n': 5,
            'auto_apply': False,
            'confidence_threshold': 0.7
        },
        'notification': {
            'email': False,
            'sns': False
        }
    }
    
    response = lambda_handler(test_event, None)
    print(json.dumps(response, indent=2)) 