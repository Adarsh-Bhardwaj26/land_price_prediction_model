import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

def prepare_your_data(csv_file_path):
    """
    Prepare your actual land price data for the enhanced prediction system
    
    Args:
        csv_file_path (str): Path to your CSV file with the land price data
    
    Returns:
        pd.DataFrame: Processed data ready for training
    """
    
    print("Loading your land price data...")
    
    # Load the data
    df = pd.read_csv(csv_file_path)
    
    print(f"Loaded {len(df)} records")
    print(f"Columns: {list(df.columns)}")
    print("\nData types:")
    print(df.dtypes)
    
    # Display basic statistics
    print("\nBasic statistics:")
    print(df.describe())
    
    # Check for missing values
    print("\nMissing values:")
    print(df.isnull().sum())
    
    # Display unique land types
    print("\nUnique land types:")
    print(df['landType'].value_counts())
    
    return df

def analyze_data_distribution(df):
    """
    Analyze the distribution of your data
    """
    print("\n" + "="*50)
    print("DATA ANALYSIS")
    print("="*50)
    
    # Price analysis
    print(f"\nPrice per sqft statistics:")
    print(f"Mean: ₹{df['price_per_sqft'].mean():,.2f}")
    print(f"Median: ₹{df['price_per_sqft'].median():,.2f}")
    print(f"Min: ₹{df['price_per_sqft'].min():,.2f}")
    print(f"Max: ₹{df['price_per_sqft'].max():,.2f}")
    print(f"Std: ₹{df['price_per_sqft'].std():,.2f}")
    
    # Area analysis
    print(f"\nArea statistics:")
    print(f"Mean: {df['area'].mean():,.0f} sq ft")
    print(f"Median: {df['area'].median():,.0f} sq ft")
    print(f"Min: {df['area'].min():,.0f} sq ft")
    print(f"Max: {df['area'].max():,.0f} sq ft")
    
    # Price by land type
    print(f"\nAverage price per sqft by land type:")
    price_by_type = df.groupby('landType')['price_per_sqft'].agg(['mean', 'count', 'std'])
    for land_type, stats in price_by_type.iterrows():
        print(f"{land_type}: ₹{stats['mean']:,.2f} (±₹{stats['std']:,.2f}) - {stats['count']} properties")
    
    # Distance analysis
    distance_cols = ['dist_to_hospital_km', 'dist_to_school_km', 'dist_to_park_km', 'dist_to_mall_km']
    print(f"\nAverage distances to amenities:")
    for col in distance_cols:
        amenity = col.replace('dist_to_', '').replace('_km', '').title()
        print(f"{amenity}: {df[col].mean():.2f} km (±{df[col].std():.2f})")

def clean_and_enhance_data(df):
    """
    Clean and enhance your data for better predictions
    """
    print("\n" + "="*50)
    print("DATA CLEANING & ENHANCEMENT")
    print("="*50)
    
    # Create a copy for processing
    df_clean = df.copy()
    
    # Remove extreme outliers in price_per_sqft (beyond 3 standard deviations)
    price_mean = df_clean['price_per_sqft'].mean()
    price_std = df_clean['price_per_sqft'].std()
    
    before_count = len(df_clean)
    df_clean = df_clean[
        (df_clean['price_per_sqft'] >= price_mean - 3 * price_std) &
        (df_clean['price_per_sqft'] <= price_mean + 3 * price_std)
    ]
    after_count = len(df_clean)
    print(f"Removed {before_count - after_count} extreme price outliers")
    
    # Create categorical features for land types
    df_clean['landType_Commercial'] = (df_clean['landType'] == 'Commercial plot / Land for sale').astype(int)
    df_clean['landType_Industrial'] = (df_clean['landType'] == 'Industrial land / Plot for sale').astype(int)
    df_clean['landType_Agricultural'] = (df_clean['landType'] == 'Farm / Agriculture land for sale').astype(int)
    
    # Create derived features
    df_clean['total_amenity_distance'] = (
        df_clean['dist_to_hospital_km'] + 
        df_clean['dist_to_school_km'] + 
        df_clean['dist_to_park_km'] + 
        df_clean['dist_to_mall_km']
    )
    
    df_clean['amenity_score'] = 1 / (1 + df_clean['total_amenity_distance'])  # Higher score for closer amenities
    
    # Log transform area for better distribution
    df_clean['log_area'] = np.log1p(df_clean['area'])
    
    # Create location-based features (simplified zones)
    df_clean['lat_zone'] = pd.cut(df_clean['latitude'], bins=5, labels=['South', 'South-Central', 'Central', 'North-Central', 'North'])
    df_clean['lng_zone'] = pd.cut(df_clean['longitude'], bins=5, labels=['West', 'West-Central', 'Central', 'East-Central', 'East'])
    
    print(f"Enhanced data shape: {df_clean.shape}")
    print(f"New features added: landType encoding, amenity_score, log_area, location zones")
    
    return df_clean

def train_enhanced_model(df_clean):
    """
    Train an enhanced model with your data
    """
    print("\n" + "="*50)
    print("MODEL TRAINING")
    print("="*50)
    
    # Define features for training
    feature_columns = [
        'area', 'log_area',
        'dist_to_hospital_km', 'dist_to_school_km', 'dist_to_park_km', 'dist_to_mall_km',
        'total_amenity_distance', 'amenity_score',
        'landType_Commercial', 'landType_Industrial', 'landType_Agricultural'
    ]
    
    X = df_clean[feature_columns]
    y = df_clean['price_per_sqft']
    
    print(f"Training features: {feature_columns}")
    print(f"Training data shape: X={X.shape}, y={y.shape}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    print("Training Random Forest model...")
    model.fit(X_train_scaled, y_train)
    
    # Evaluate model
    train_pred = model.predict(X_train_scaled)
    test_pred = model.predict(X_test_scaled)
    
    train_r2 = r2_score(y_train, train_pred)
    test_r2 = r2_score(y_test, test_pred)
    train_mae = mean_absolute_error(y_train, train_pred)
    test_mae = mean_absolute_error(y_test, test_pred)
    
    print(f"\nModel Performance:")
    print(f"Training R²: {train_r2:.3f}")
    print(f"Testing R²: {test_r2:.3f}")
    print(f"Training MAE: ₹{train_mae:,.2f}")
    print(f"Testing MAE: ₹{test_mae:,.2f}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\nFeature Importance:")
    for _, row in feature_importance.iterrows():
        print(f"{row['feature']}: {row['importance']:.3f} ({row['importance']*100:.1f}%)")
    
    return model, scaler, feature_importance

def create_prediction_examples(df_clean, model, scaler):
    """
    Create prediction examples using your model
    """
    print("\n" + "="*50)
    print("PREDICTION EXAMPLES")
    print("="*50)
    
    # Define some test locations in Mumbai
    test_cases = [
        {
            'name': 'Bandra West - Premium Commercial',
            'area': 5000,
            'landType': 'Commercial plot / Land for sale',
            'dist_to_hospital_km': 0.5,
            'dist_to_school_km': 0.3,
            'dist_to_park_km': 0.2,
            'dist_to_mall_km': 0.4
        },
        {
            'name': 'Andheri East - Industrial',
            'area': 15000,
            'landType': 'Industrial land / Plot for sale',
            'dist_to_hospital_km': 1.0,
            'dist_to_school_km': 0.8,
            'dist_to_park_km': 0.5,
            'dist_to_mall_km': 1.2
        },
        {
            'name': 'Thane - Agricultural',
            'area': 50000,
            'landType': 'Farm / Agriculture land for sale',
            'dist_to_hospital_km': 2.0,
            'dist_to_school_km': 1.5,
            'dist_to_park_km': 0.0,
            'dist_to_mall_km': 3.0
        }
    ]
    
    feature_columns = [
        'area', 'log_area',
        'dist_to_hospital_km', 'dist_to_school_km', 'dist_to_park_km', 'dist_to_mall_km',
        'total_amenity_distance', 'amenity_score',
        'landType_Commercial', 'landType_Industrial', 'landType_Agricultural'
    ]
    
    for case in test_cases:
        # Create feature vector
        features = {
            'area': case['area'],
            'log_area': np.log1p(case['area']),
            'dist_to_hospital_km': case['dist_to_hospital_km'],
            'dist_to_school_km': case['dist_to_school_km'],
            'dist_to_park_km': case['dist_to_park_km'],
            'dist_to_mall_km': case['dist_to_mall_km'],
            'total_amenity_distance': sum([
                case['dist_to_hospital_km'], case['dist_to_school_km'],
                case['dist_to_park_km'], case['dist_to_mall_km']
            ]),
            'landType_Commercial': 1 if 'Commercial' in case['landType'] else 0,
            'landType_Industrial': 1 if 'Industrial' in case['landType'] else 0,
            'landType_Agricultural': 1 if 'Agriculture' in case['landType'] or 'Farm' in case['landType'] else 0,
        }
        
        features['amenity_score'] = 1 / (1 + features['total_amenity_distance'])
        
        # Create dataframe and predict
        X_pred = pd.DataFrame([features])[feature_columns]
        X_pred_scaled = scaler.transform(X_pred)
        
        predicted_price_per_sqft = model.predict(X_pred_scaled)[0]
        total_predicted_price = predicted_price_per_sqft * case['area']
        
        print(f"\n{case['name']}:")
        print(f"  Area: {case['area']:,} sq ft")
        print(f"  Land Type: {case['landType']}")
        print(f"  Predicted Price per sq ft: ₹{predicted_price_per_sqft:,.2f}")
        print(f"  Total Predicted Price: ₹{total_predicted_price:,.2f}")
        print(f"  Distances - Hospital: {case['dist_to_hospital_km']}km, School: {case['dist_to_school_km']}km")

def save_processed_data(df_clean, output_file='preprocessed_plots_data.csv'):
    """
    Save the processed data for use with the Flask app
    """
    print(f"\n" + "="*50)
    print("SAVING PROCESSED DATA")
    print("="*50)
    
    # Select only the columns needed for the Flask app
    required_columns = [
        'price', 'area', 'landType', 'location', 'latitude', 'longitude',
        'dist_to_hospital_km', 'dist_to_school_km', 'dist_to_park_km', 'dist_to_mall_km',
        'price_per_sqft'
    ]
    
    df_final = df_clean[required_columns].copy()
    
    # Save to CSV
    df_final.to_csv(output_file, index=False)
    print(f"Saved {len(df_final)} records to {output_file}")
    print(f"Columns in final dataset: {list(df_final.columns)}")
    
    return df_final

def main():
    """
    Main function to process your land price data
    """
    print("Mumbai Land Price Data Preparation")
    print("="*50)
    
    # Load your data file
    csv_file = input("Enter the path to your CSV file (or press Enter for default 'your_data.csv'): ").strip()
    if not csv_file:
        csv_file = "your_data.csv"
    
    try:
        # Step 1: Load and analyze data
        df = prepare_your_data(csv_file)
        
        # Step 2: Analyze distribution
        analyze_data_distribution(df)
        
        # Step 3: Clean and enhance data
        df_clean = clean_and_enhance_data(df)
        
        # Step 4: Train enhanced model
        model, scaler, feature_importance = train_enhanced_model(df_clean)
        
        # Step 5: Create prediction examples
        create_prediction_examples(df_clean, model, scaler)
        
        # Step 6: Save processed data
        df_final = save_processed_data(df_clean)
        
        print("\n" + "="*50)
        print("DATA PREPARATION COMPLETE!")
        print("="*50)
        print(f"Your data is now ready for the enhanced land price prediction system.")
        print(f"Key insights:")
        print(f"- Total properties: {len(df_final)}")
        print(f"- Average price per sq ft: ₹{df_final['price_per_sqft'].mean():,.2f}")
        print(f"- Most important features: {feature_importance.head(3)['feature'].tolist()}")
        print(f"\nNext steps:")
        print(f"1. Copy the processed data file 'preprocessed_plots_data.csv' to your Flask app directory")
        print(f"2. Configure your Google Maps API key")
        print(f"3. Run the Flask app and test the enhanced prediction system!")
        
    except FileNotFoundError:
        print(f"Error: File '{csv_file}' not found.")
        print("Please ensure the file exists and try again.")
    except Exception as e:
        print(f"Error processing data: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()