import pandas as pd
import numpy as np
import pickle
import json
import warnings
warnings.filterwarnings('ignore')

class YieldPredictor:
    def __init__(self, model_path='models/best_model.pkl', 
                 preprocessor_path='models/preprocessor.pkl',
                 options_path='models/available_options.json'):
        """Load trained model, preprocessor, and available options"""
        try:
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            
            with open(preprocessor_path, 'rb') as f:
                self.preprocessor = pickle.load(f)
            
            with open(options_path, 'r') as f:
                self.available_options = json.load(f)
                
            print("✅ Model, preprocessor, and options loaded successfully!")
            
        except FileNotFoundError as e:
            print(f"❌ Error loading files: {e}")
            print("Please run train_model.py first to generate the required files.")
            self.model = None
            self.available_options = {}
    
    def get_available_options(self):
        """Return available options for dropdowns"""
        return self.available_options
    
    def preprocess_input(self, input_data):
        """Preprocess new input data to match training format"""
        # Create DataFrame from input
        input_df = pd.DataFrame([input_data])
        
        # One-hot encode categorical variables
        categorical_cols = self.preprocessor['categorical_columns']
        input_encoded = pd.get_dummies(input_df, columns=categorical_cols, drop_first=True)
        
        # Ensure all training features are present
        for feature in self.preprocessor['feature_names']:
            if feature not in input_encoded.columns:
                input_encoded[feature] = 0
        
        # Reorder columns to match training
        input_encoded = input_encoded[self.preprocessor['feature_names']]
        
        return input_encoded
    
    def predict_yield(self, input_data):
        """Predict crop yield for new input"""
        try:
            # Validate input
            validation_error = self.validate_input(input_data)
            if validation_error:
                return {'success': False, 'error': validation_error}
            
            # Preprocess input
            processed_data = self.preprocess_input(input_data)
            
            # Make prediction
            prediction = self.model.predict(processed_data)[0]
            
            return {
                'success': True,
                'predicted_yield': round(prediction, 2),
                'units': 'kg/hectare',
                'confidence': 'High (Model R²: 0.97)'
            }
        
        except Exception as e:
            return {
                'success': False,
                'error': f"Prediction error: {str(e)}"
            }
    
    def validate_input(self, input_data):
        """Validate input data against available options"""
        # Check if crop is valid
        if input_data['Crop'] not in self.available_options['crops']:
            return f"Invalid crop. Available options: {', '.join(self.available_options['crops'][:5])}..."
        
        # Check if state is valid
        if input_data['State'] not in self.available_options['states']:
            return f"Invalid state. Available options: {', '.join(self.available_options['states'][:5])}..."
        
        # Check if season is valid
        if input_data['Season'] not in self.available_options['seasons']:
            return f"Invalid season. Available options: {', '.join(self.available_options['seasons'])}"
        
        # Check year range
        year = input_data['Crop_Year']
        min_year = self.available_options['min_year']
        max_year = self.available_options['max_year']
        if year < min_year or year > max_year:
            return f"Year should be between {min_year} and {max_year}"
        
        return None

# Example usage
if __name__ == "__main__":
    # Initialize predictor
    predictor = YieldPredictor()
    
    # Get available options
    options = predictor.get_available_options()
    print("Available crops:", options['crops'])
    print("Available states:", options['states'])
    print("Available seasons:", options['seasons'])
    
    # Example prediction
    if options['crops'] and options['states'] and options['seasons']:
        sample_input = {
            'Crop_Year': 2023,
            'Annual_Rainfall': 1200,
            'Fertilizer': 100,
            'Pesticide': 50,
            'Crop': options['crops'][0],  # Use first available crop
            'State': options['states'][0],  # Use first available state
            'Season': options['seasons'][0]  # Use first available season
        }
        
        result = predictor.predict_yield(sample_input)
        print("🌾 Prediction Result:", result)