import googlemaps
import pandas as pd
import numpy as np
from geopy.distance import geodesic
import requests
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import pickle
import os

class AmenitiesCalculator:
    def __init__(self, google_maps_api_key):
        """
        Initialize the amenities calculator with Google Maps API
        """
        self.gmaps = googlemaps.Client(key=google_maps_api_key)
        self.amenity_types = {
            'hospital': 'hospital',
            'school': 'school',
            'park': 'park',
            'shopping_mall': 'shopping_mall',
            'metro_station': 'subway_station',
            'bus_stop': 'bus_station',
            'restaurant': 'restaurant',
            'bank': 'bank',
            'atm': 'atm',
            'pharmacy': 'pharmacy'
        }
    
    def find_nearest_amenities(self, latitude, longitude, radius=5000):
        """
        Find nearest amenities for given coordinates
        
        Args:
            latitude (float): Latitude of the location
            longitude (float): Longitude of the location
            radius (int): Search radius in meters (default 5km)
        
        Returns:
            dict: Dictionary with distances to nearest amenities
        """
        location = (latitude, longitude)
        amenity_distances = {}
        
        for amenity_name, place_type in self.amenity_types.items():
            try:
                # Search for nearby places
                places_result = self.gmaps.places_nearby(
                    location=location,
                    radius=radius,
                    type=place_type
                )
                
                if places_result['results']:
                    # Find the nearest place
                    nearest_distance = float('inf')
                    
                    for place in places_result['results']:
                        place_location = place['geometry']['location']
                        place_coords = (place_location['lat'], place_location['lng'])
                        
                        # Calculate distance using geodesic
                        distance = geodesic(location, place_coords).kilometers
                        
                        if distance < nearest_distance:
                            nearest_distance = distance
                    
                    amenity_distances[f'distance_to_{amenity_name}'] = round(nearest_distance, 2)
                else:
                    # If no amenity found within radius, set to maximum distance
                    amenity_distances[f'distance_to_{amenity_name}'] = radius / 1000  # Convert to km
                    
            except Exception as e:
                print(f"Error finding {amenity_name}: {str(e)}")
                amenity_distances[f'distance_to_{amenity_name}'] = radius / 1000
        
        return amenity_distances
    
    def get_area_demographics(self, latitude, longitude):
        """
        Get additional area information like population density, commercial activity
        """
        try:
            # Use reverse geocoding to get area information
            geocode_result = self.gmaps.reverse_geocode((latitude, longitude))
            
            area_info = {
                'locality': None,
                'sublocality': None,
                'administrative_area': None
            }
            
            if geocode_result:
                for component in geocode_result[0]['address_components']:
                    types = component['types']
                    
                    if 'locality' in types:
                        area_info['locality'] = component['long_name']
                    elif 'sublocality' in types:
                        area_info['sublocality'] = component['long_name']
                    elif 'administrative_area_level_1' in types:
                        area_info['administrative_area'] = component['long_name']
            
            return area_info
            
        except Exception as e:
            print(f"Error getting area demographics: {str(e)}")
            return {'locality': None, 'sublocality': None, 'administrative_area': None}

class LandPricePredictor:
    def __init__(self, model_path=None):
        """
        Initialize the land price predictor
        """
        self.model = None
        self.scaler = StandardScaler()
        self.feature_importance = {}
        self.land_type_mapping = {
            'Commercial plot / Land for sale': 'Commercial',
            'Industrial land / Plot for sale': 'Industrial', 
            'Farm / Agriculture land for sale': 'Agricultural'
        }
        
        if model_path:
            self.load_model(model_path)
    
    def prepare_features(self, amenity_data, area, land_type='Commercial'):
        """
        Prepare features for prediction based on your actual data structure
        
        Args:
            amenity_data (dict): Distances to various amenities
            area (float): Area in square feet
            land_type (str): Type of land (Commercial/Industrial/Agricultural)
        
        Returns:
            pd.DataFrame: Prepared features matching your dataset
        """
        # Map amenities to your column names
        features = {
            'area': area,
            'dist_to_hospital_km': amenity_data.get('distance_to_hospital', 0.5),
            'dist_to_school_km': amenity_data.get('distance_to_school', 0.5),
            'dist_to_park_km': amenity_data.get('distance_to_park', 0.5),
            'dist_to_mall_km': amenity_data.get('distance_to_shopping_mall', 1.0),
        }
        
        # Add land type as categorical features
        features['landType_Commercial'] = 1 if 'commercial' in land_type.lower() else 0
        features['landType_Industrial'] = 1 if 'industrial' in land_type.lower() else 0
        features['landType_Agricultural'] = 1 if 'farm' in land_type.lower() or 'agriculture' in land_type.lower() else 0
        
        return pd.DataFrame([features])
    
    def train_model(self, training_data_path):
        """
        Train the model with your actual historical data
        """
        try:
            # Load your actual training data
            data = pd.read_csv(training_data_path)
            print(f"Loaded {len(data)} records from training data")
            
            # Create categorical features from landType
            data['landType_Commercial'] = (data['landType'] == 'Commercial plot / Land for sale').astype(int)
            data['landType_Industrial'] = (data['landType'] == 'Industrial land / Plot for sale').astype(int) 
            data['landType_Agricultural'] = (data['landType'] == 'Farm / Agriculture land for sale').astype(int)
            
            # Prepare features - using your exact column names
            feature_columns = [
                'area', 'dist_to_hospital_km', 'dist_to_school_km', 
                'dist_to_park_km', 'dist_to_mall_km',
                'landType_Commercial', 'landType_Industrial', 'landType_Agricultural'
            ]
            
            X = data[feature_columns]
            y = data['price_per_sqft']  # Your target variable
            
            print(f"Features shape: {X.shape}")
            print(f"Target shape: {y.shape}")
            print(f"Feature columns: {feature_columns}")
            
            # Handle any missing values
            X = X.fillna(X.mean())
            
            # Scale features
            X_scaled = self.scaler.fit_transform(X)
            
            # Train Random Forest model with parameters suitable for your data size
            self.model = RandomForestRegressor(
                n_estimators=100, 
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42
            )
            self.model.fit(X_scaled, y)
            
            # Calculate feature importance
            importance_scores = self.model.feature_importances_
            self.feature_importance = dict(zip(feature_columns, importance_scores))
            
            # Print model performance
            train_score = self.model.score(X_scaled, y)
            print(f"Model training completed. R² score: {train_score:.3f}")
            
            return True
            
        except Exception as e:
            print(f"Error training model: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
    
    def predict_price(self, features_df):
        """
        Predict land price based on features
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        try:
            # Scale features
            features_scaled = self.scaler.transform(features_df)
            
            # Make prediction
            price_per_sqft = self.model.predict(features_scaled)[0]
            
            return max(0, price_per_sqft)  # Ensure positive price
            
        except Exception as e:
            print(f"Error predicting price: {str(e)}")
            return None
    
    def get_feature_importance(self):
        """
        Get feature importance scores
        """
        if not self.feature_importance:
            return "Model not trained yet"
        
        # Sort by importance
        sorted_importance = sorted(self.feature_importance.items(), 
                                 key=lambda x: x[1], reverse=True)
        
        importance_text = "Feature Importance Analysis:\n\n"
        for feature, importance in sorted_importance:
            percentage = importance * 100
            importance_text += f"{feature.replace('_', ' ').title()}: {percentage:.2f}%\n"
        
        return importance_text
    
    def save_model(self, model_path):
        """
        Save trained model and scaler
        """
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_importance': self.feature_importance
        }
        
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self, model_path):
        """
        Load trained model and scaler
        """
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.feature_importance = model_data['feature_importance']
            
            return True
            
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            return False

# Integration function for your Flask app
def process_location_click(latitude, longitude, area, land_type, google_maps_api_key, model_path=None):
    """
    Main function to process map click and return price prediction
    Updated to match your data structure
    
    Args:
        latitude (float): Clicked latitude
        longitude (float): Clicked longitude
        area (float): Area in square feet
        land_type (str): Type of land (Commercial/Industrial/Agricultural)
        google_maps_api_key (str): Google Maps API key
        model_path (str): Path to trained model
    
    Returns:
        dict: Prediction results and amenity distances
    """
    try:
        # Initialize amenities calculator
        amenities_calc = AmenitiesCalculator(google_maps_api_key)
        
        # Find nearest amenities
        print("Finding nearest amenities...")
        amenity_distances = amenities_calc.find_nearest_amenities(latitude, longitude)
        
        # Get area demographics
        area_info = amenities_calc.get_area_demographics(latitude, longitude)
        
        # Initialize price predictor
        price_predictor = LandPricePredictor(model_path)
        
        # If no pre-trained model, return amenities only
        if price_predictor.model is None:
            print("No pre-trained model found. Returning amenities data only.")
            return {
                'amenity_distances': amenity_distances,
                'area_info': area_info,
                'predicted_price_per_sqft': None,
                'total_predicted_price': None,
                'feature_importance': "Model not available - please train the model first",
                'coordinates': {'lat': latitude, 'lng': longitude}
            }
        
        # Prepare features for prediction using your data structure
        features_df = price_predictor.prepare_features(amenity_distances, area, land_type)
        
        # Predict price
        price_per_sqft = price_predictor.predict_price(features_df)
        total_price = price_per_sqft * area if price_per_sqft else None
        
        # Get feature importance
        feature_importance = price_predictor.get_feature_importance()
        
        return {
            'amenity_distances': amenity_distances,
            'area_info': area_info,
            'predicted_price_per_sqft': price_per_sqft,
            'total_predicted_price': total_price,
            'feature_importance': feature_importance,
            'coordinates': {'lat': latitude, 'lng': longitude},
            'model_ready': True
        }
        
    except Exception as e:
        print(f"Error processing location: {str(e)}")
        import traceback
        traceback.print_exc()
        return {
            'error': str(e),
            'amenity_distances': {},
            'predicted_price_per_sqft': None,
            'model_ready': False
        }

# Example usage and testing
if __name__ == "__main__":
    # Test the functionality with actual Mumbai data points
    test_locations = [
        {"lat": 19.0760, "lng": 72.8777, "area": 5000, "land_type": "Commercial", "name": "Mumbai Central"},
        {"lat": 19.1136, "lng": 72.8697, "area": 3000, "land_type": "Industrial", "name": "Andheri East"},
        {"lat": 18.9581, "lng": 72.8320, "area": 27224, "land_type": "Agricultural", "name": "Karjat Area"}
    ]
    
    # You'll need to add your Google Maps API key
    api_key = "AIzaSyCLbhzlGoJfqCoGx2MchE_d9gnMJ3g_zIw"
    
    for location in test_locations:
        print(f"\n=== Testing {location['name']} ===")
        result = process_location_click(
            location['lat'], location['lng'], 
            location['area'], location['land_type'], 
            api_key
        )
        
        if 'error' not in result:
            print(f"Predicted price per sqft: ₹{result.get('predicted_price_per_sqft', 'N/A')}")
            print(f"Nearest hospital: {result['amenity_distances'].get('distance_to_hospital', 'N/A')} km")
            print(f"Nearest school: {result['amenity_distances'].get('distance_to_school', 'N/A')} km")
        else:
            print(f"Error: {result['error']}")

    # Example of training with your data
    print("\n=== Training Model Example ===")
    predictor = LandPricePredictor()
    
    # Make sure your CSV file is named correctly
    training_file = "preprocessed_plots_data.csv" 
    if os.path.exists(training_file):
        success = predictor.train_model(training_file)
        if success:
            print("Model trained successfully!")
            print(predictor.get_feature_importance())
        else:
            print("Training failed!")
    else:
        print(f"Training data file not found: {training_file}")
        print("Please ensure your CSV file has the correct column names:")
        print("price, area, landType, location, latitude, longitude, dist_to_hospital_km, dist_to_school_km, dist_to_park_km, dist_to_mall_km, price_per_sqft")