import pandas as pd
import numpy as np
import pickle
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings('ignore')

def debug_model():
    print("🔍 DEBUGGING MODEL PREDICTIONS")
    print("=" * 50)
    
    # Load the trained model and preprocessor
    try:
        with open('models/best_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        with open('models/preprocessor.pkl', 'rb') as f:
            preprocessor = pickle.load(f)
        
        with open('models/available_options.json', 'r') as f:
            options = json.load(f)
        
        print("✅ Model files loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model files: {e}")
        return
    
    # Test with different inputs
    test_inputs = [
        {
            'Crop_Year': 2019,
            'Annual_Rainfall': 1200,
            'Fertilizer': 150,
            'Pesticide': 50,
            'Crop': 'Rice',
            'State': 'Punjab',
            'Season': 'Kharif'
        },
        {
            'Crop_Year': 2019,
            'Annual_Rainfall': 800,
            'Fertilizer': 50,
            'Pesticide': 10,
            'Crop': 'Wheat',
            'State': 'Maharashtra',
            'Season': 'Rabi'
        },
        {
            'Crop_Year': 2019,
            'Annual_Rainfall': 2000,
            'Fertilizer': 300,
            'Pesticide': 100,
            'Crop': 'Cotton',
            'State': 'Gujarat',
            'Season': 'Summer'
        }
    ]
    
    print("\n🧪 TESTING PREDICTIONS:")
    print("-" * 30)
    
    for i, input_data in enumerate(test_inputs, 1):
        # Preprocess the input
        input_df = pd.DataFrame([input_data])
        
        # One-hot encode categorical variables
        categorical_cols = preprocessor['categorical_columns']
        input_encoded = pd.get_dummies(input_df, columns=categorical_cols, drop_first=True)
        
        # Ensure all training features are present
        for feature in preprocessor['feature_names']:
            if feature not in input_encoded.columns:
                input_encoded[feature] = 0
        
        # Reorder columns to match training
        input_encoded = input_encoded[preprocessor['feature_names']]
        
        # Make prediction
        prediction = model.predict(input_encoded)[0]
        
        print(f"\nTest {i}:")
        print(f"  Input: {input_data['Crop']} in {input_data['State']}")
        print(f"  Rainfall: {input_data['Annual_Rainfall']}mm")
        print(f"  Prediction: {prediction:.2f} kg/hectare")
    
    # Check model feature importance
    print("\n📊 MODEL ANALYSIS:")
    print("-" * 30)
    
    if hasattr(model, 'feature_importances_'):
        feature_importance = pd.DataFrame({
            'feature': preprocessor['feature_names'],
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n🔝 Top 10 Most Important Features:")
        print(feature_importance.head(10))
        
        # Check if any features have zero importance
        zero_importance = feature_importance[feature_importance['importance'] == 0]
        if len(zero_importance) > 0:
            print(f"\n⚠️  {len(zero_importance)} features have zero importance")
    else:
        print("❌ Model doesn't have feature_importances_ attribute")
    
    # Check if all predictions are the same
    predictions = [model.predict(input_encoded)[0] for input_data in test_inputs]
    if len(set([round(p, 2) for p in predictions])) == 1:
        print(f"\n🚨 CRITICAL ISSUE: All predictions are the same: {predictions[0]:.2f}")
        print("   This indicates the model is not learning from the features!")

if __name__ == "__main__":
    debug_model()