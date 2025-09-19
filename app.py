from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import os
import json
from datetime import datetime
import logging

# Import our enhanced amenities calculator
from amenities_calculator import process_location_click, LandPricePredictor, AmenitiesCalculator

app = Flask(__name__)
CORS(app)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
class Config:
    GOOGLE_MAPS_API_KEY = os.environ.get('GOOGLE_MAPS_API_KEY', 'AIzaSyB6EjGvlO3ULP2sr74dWXFB9F9-eLQ_SCc')
    MODEL_PATH = os.path.join(os.getcwd(), 'land_price_model.pkl')
    TRAINING_DATA_PATH = os.path.join(os.getcwd(), 'preprocessed_plots_data.csv')

config = Config()

# Initialize global predictor instance
price_predictor = None

def initialize_model():
    """Initialize or load the trained model"""
    global price_predictor
    try:
        price_predictor = LandPricePredictor()
        
        # Try to load existing model
        if os.path.exists(config.MODEL_PATH):
            success = price_predictor.load_model(config.MODEL_PATH)
            if success:
                logger.info("Model loaded successfully")
                return True
            else:
                logger.warning("Failed to load existing model")
        
        # If no model exists or loading failed, try to train new model
        if os.path.exists(config.TRAINING_DATA_PATH):
            logger.info("Training new model...")
            success = price_predictor.train_model(config.TRAINING_DATA_PATH)
            if success:
                # Save the trained model
                price_predictor.save_model(config.MODEL_PATH)
                logger.info("Model trained and saved successfully")
                return True
            else:
                logger.error("Failed to train model")
        else:
            logger.warning(f"Training data not found at {config.TRAINING_DATA_PATH}")
        
        return False
        
    except Exception as e:
        logger.error(f"Error initializing model: {str(e)}")
        return False

@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')

@app.route('/predict_with_amenities', methods=['POST'])
def predict_with_amenities():
    """Enhanced prediction endpoint with automatic amenities calculation"""
    try:
        # Get request data
        data = request.get_json()
        
        # Validate required parameters
        required_params = ['latitude', 'longitude', 'area', 'land_type']
        for param in required_params:
            if param not in data:
                return jsonify({'error': f'Missing required parameter: {param}'}), 400
        
        latitude = float(data['latitude'])
        longitude = float(data['longitude'])
        area = float(data['area'])  # Changed from area_sqft to match your data
        land_type = data['land_type']
        
        logger.info(f"Processing prediction for location: {latitude}, {longitude}, area: {area}, type: {land_type}")
        
        # Validate coordinates (Mumbai bounds approximately)
        if not (18.8 <= latitude <= 19.5 and 72.6 <= longitude <= 73.5):
            return jsonify({'error': 'Location outside Mumbai/Thane boundaries'}), 400
        
        # Check if Google Maps API key is configured
        # if not config.GOOGLE_MAPS_API_KEY or config.GOOGLE_MAPS_API_KEY == 'AIzaSyB6EjGvlO3ULP2sr74dWXFB9F9-eLQ_SCc':
        #     return jsonify({'error': 'Google Maps API key not configured'}), 500
        
        # Process location and get prediction
        result = process_location_click(
            latitude=latitude,
            longitude=longitude,
            area=area,
            land_type=land_type,
            google_maps_api_key=config.GOOGLE_MAPS_API_KEY,
            model_path=config.MODEL_PATH if os.path.exists(config.MODEL_PATH) else None
        )
        
        # Add timestamp to result
        result['timestamp'] = datetime.now().isoformat()
        result['status'] = 'success'
        
        logger.info("Prediction completed successfully")
        return jsonify(result)
        
    except ValueError as e:
        logger.error(f"Value error in prediction: {str(e)}")
        return jsonify({'error': f'Invalid input data: {str(e)}'}), 400
    except Exception as e:
        logger.error(f"Error in prediction: {str(e)}")
        return jsonify({'error': 'Internal server error occurred'}), 500

@app.route('/train_model', methods=['POST'])
def train_model():
    """Endpoint to train or retrain the model"""
    try:
        global price_predictor
        
        # Check if training data exists
        if not os.path.exists(config.TRAINING_DATA_PATH):
            return jsonify({'error': 'Training data file not found'}), 400
        
        # Initialize predictor if not exists
        if price_predictor is None:
            price_predictor = LandPricePredictor()
        
        # Train the model
        success = price_predictor.train_model(config.TRAINING_DATA_PATH)
        
        if success:
            # Save the trained model
            price_predictor.save_model(config.MODEL_PATH)
            
            # Get feature importance
            feature_importance = price_predictor.get_feature_importance()
            
            return jsonify({
                'status': 'success',
                'message': 'Model trained successfully',
                'feature_importance': feature_importance,
                'timestamp': datetime.now().isoformat()
            })
        else:
            return jsonify({'error': 'Failed to train model'}), 500
            
    except Exception as e:
        logger.error(f"Error training model: {str(e)}")
        return jsonify({'error': 'Failed to train model'}), 500

@app.route('/model_info', methods=['GET'])
def model_info():
    """Get information about the current model"""
    try:
        global price_predictor
        
        if price_predictor is None or price_predictor.model is None:
            return jsonify({
                'status': 'no_model',
                'message': 'No model loaded',
                'model_exists': os.path.exists(config.MODEL_PATH),
                'training_data_exists': os.path.exists(config.TRAINING_DATA_PATH)
            })
        
        # Get feature importance if available
        feature_importance = price_predictor.get_feature_importance()
        
        return jsonify({
            'status': 'model_loaded',
            'message': 'Model is ready for predictions',
            'feature_importance': feature_importance,
            'model_file_exists': os.path.exists(config.MODEL_PATH),
            'training_data_exists': os.path.exists(config.TRAINING_DATA_PATH)
        })
        
    except Exception as e:
        logger.error(f"Error getting model info: {str(e)}")
        return jsonify({'error': 'Failed to get model information'}), 500

@app.route('/test_amenities', methods=['POST'])
def test_amenities():
    """Test endpoint to check amenities calculation without prediction"""
    try:
        data = request.get_json()
        latitude = float(data['latitude'])
        longitude = float(data['longitude'])
        
        # Check API key
        if not config.GOOGLE_MAPS_API_KEY or config.GOOGLE_MAPS_API_KEY == 'AIzaSyCLbhzlGoJfqCoGx2MchE_d9gnMJ3g_zIw':
            return jsonify({'error': 'Google Maps API key not configured'}), 500
        
        # Initialize amenities calculator
        amenities_calc = AmenitiesCalculator(config.GOOGLE_MAPS_API_KEY)
        
        # Find nearest amenities
        amenity_distances = amenities_calc.find_nearest_amenities(latitude, longitude)
        
        # Get area demographics
        area_info = amenities_calc.get_area_demographics(latitude, longitude)
        
        return jsonify({
            'status': 'success',
            'amenity_distances': amenity_distances,
            'area_info': area_info,
            'coordinates': {'lat': latitude, 'lng': longitude}, 
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error testing amenities: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/upload_training_data', methods=['POST'])
def upload_training_data():
    """Upload new training data"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if file and file.filename.endswith('.csv'):
            # Save the uploaded file
            file.save(config.TRAINING_DATA_PATH)
            
            return jsonify({
                'status': 'success',
                'message': 'Training data uploaded successfully',
                'filename': file.filename,
                'timestamp': datetime.now().isoformat()
            })
        else:
            return jsonify({'error': 'Please upload a CSV file'}), 400
            
    except Exception as e:
        logger.error(f"Error uploading training data: {str(e)}")
        return jsonify({'error': 'Failed to upload training data'}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    try:
        return jsonify({
            'status': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'google_maps_configured': bool(config.GOOGLE_MAPS_API_KEY and config.GOOGLE_MAPS_API_KEY != 'AIzaSyCLbhzlGoJfqCoGx2MchE_d9gnMJ3g_zIw'),
            'model_loaded': price_predictor is not None and price_predictor.model is not None,
            'training_data_available': os.path.exists(config.TRAINING_DATA_PATH)
        })
    except Exception as e:
        return jsonify({'status': 'unhealthy', 'error': str(e)}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

# Configuration endpoint for frontend
@app.route('/config', methods=['GET'])
def get_config():
    """Get configuration for frontend"""
    return jsonify({
        'google_maps_api_key': config.GOOGLE_MAPS_API_KEY,
        'features_available': {
            'amenities_calculation': bool(config.GOOGLE_MAPS_API_KEY and config.GOOGLE_MAPS_API_KEY != 'AIzaSyCLbhzlGoJfqCoGx2MchE_d9gnMJ3g_zIw'),
            'price_prediction': price_predictor is not None and price_predictor.model is not None
        }
    })

def setup_sample_data():
    """Create sample training data matching your actual data structure if none exists"""
    if not os.path.exists(config.TRAINING_DATA_PATH):
        logger.info("Creating sample training data based on your data structure...")
        
        import pandas as pd
        import numpy as np
        
        # Use your actual data structure
        sample_data = {
            'price': [],
            'area': [],
            'landType': [],
            'location': [],
            'latitude': [],
            'longitude': [],
            'dist_to_hospital_km': [],
            'dist_to_school_km': [],
            'dist_to_park_km': [],
            'dist_to_mall_km': [],
            'price_per_sqft': []
        }
        
        # Generate realistic sample data for Mumbai
        np.random.seed(42)
        n_samples = 100
        
        land_types = [
            'Commercial plot / Land for sale',
            'Industrial land / Plot for sale', 
            'Farm / Agriculture land for sale'
        ]
        
        locations = [
            'Andheri East, Mumbai',
            'Bandra West, Mumbai',
            'Powai, Mumbai',
            'Lower Parel, Mumbai',
            'Borivali East, Mumbai',
            'Thane West, Mumbai',
            'Navi Mumbai'
        ]
        
        for i in range(n_samples):
            # Random area based on your data distribution
            if np.random.random() < 0.3:  # 30% small commercial plots
                area = np.random.randint(1000, 10000)
            elif np.random.random() < 0.6:  # 30% medium plots
                area = np.random.randint(10000, 50000)
            else:  # 40% large plots
                area = np.random.randint(50000, 500000)
            
            # Random location in Mumbai/Thane bounds
            lat = np.random.uniform(18.9, 19.3)
            lng = np.random.uniform(72.7, 73.2)
            
            land_type = np.random.choice(land_types)
            location = np.random.choice(locations)
            
            # Realistic distances based on your data
            hospital_dist = np.random.uniform(0.1, 2.0)
            school_dist = np.random.uniform(0.1, 1.5)
            park_dist = np.random.uniform(0.0, 1.0)
            mall_dist = np.random.uniform(0.0, 2.0)
            
            # Price calculation based on your data patterns
            if 'Commercial' in land_type:
                base_price_per_sqft = np.random.uniform(15000, 60000)
            elif 'Industrial' in land_type:
                base_price_per_sqft = np.random.uniform(2000, 15000)
            else:  # Agricultural
                base_price_per_sqft = np.random.uniform(200, 2000)
            
            # Adjust price based on distances (closer = more expensive)
            price_per_sqft = base_price_per_sqft
            price_per_sqft -= hospital_dist * 2000
            price_per_sqft -= school_dist * 1500
            price_per_sqft -= mall_dist * 1000
            
            # Add some random variation
            price_per_sqft *= np.random.uniform(0.8, 1.2)
            price_per_sqft = max(price_per_sqft, 100)  # Minimum price
            
            total_price = price_per_sqft * area
            
            # Add to sample data
            sample_data['price'].append(total_price)
            sample_data['area'].append(area)
            sample_data['landType'].append(land_type)
            sample_data['location'].append(location)
            sample_data['latitude'].append(lat)
            sample_data['longitude'].append(lng)
            sample_data['dist_to_hospital_km'].append(hospital_dist)
            sample_data['dist_to_school_km'].append(school_dist)
            sample_data['dist_to_park_km'].append(park_dist)
            sample_data['dist_to_mall_km'].append(mall_dist)
            sample_data['price_per_sqft'].append(price_per_sqft)
        
        # Create DataFrame and save
        df = pd.DataFrame(sample_data)
        df.to_csv(config.TRAINING_DATA_PATH, index=False)
        
        logger.info(f"Sample training data created with {n_samples} records matching your data structure")
    else:
        logger.info(f"Training data already exists at {config.TRAINING_DATA_PATH}")

if __name__ == '__main__':
    # Setup sample data if needed
    setup_sample_data()
    
    # Initialize model
    model_initialized = initialize_model()
    if not model_initialized:
        logger.warning("Model initialization failed. Manual training may be required.")
    
    # Run the Flask app
    port = int(os.environ.get('PORT', 5000))
    debug_mode = os.environ.get('DEBUG', 'False').lower() == 'true'
    
    logger.info(f"Starting Flask app on port {port}")
    logger.info(f"Google Maps API configured: {bool(config.GOOGLE_MAPS_API_KEY and config.GOOGLE_MAPS_API_KEY != 'AIzaSyCLbhzlGoJfqCoGx2MchE_d9gnMJ3g_zIw')}")
    logger.info(f"Model ready: {model_initialized}")
    
    app.run(host='0.0.0.0', port=port, debug=debug_mode)