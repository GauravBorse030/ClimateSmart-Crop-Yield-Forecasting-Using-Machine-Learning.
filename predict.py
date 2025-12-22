import pandas as pd
import numpy as np
import pickle
import json
import warnings
warnings.filterwarnings('ignore')

class FixedYieldPredictor:
    def __init__(self, model_path='models/best_model_fixed.pkl', 
                 preprocessor_path='models/preprocessor_fixed.pkl',
                 options_path='models/available_options_fixed.json'):
        """Load fixed model and preprocessor"""
        try:
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            
            with open(preprocessor_path, 'rb') as f:
                self.preprocessor = pickle.load(f)
            
            with open(options_path, 'r') as f:
                self.available_options = json.load(f)
                
            print("✅ Fixed model loaded successfully!")
            print(f"📊 Model type: {type(self.model)}")
            print(f"🔧 Features expected: {len(self.preprocessor['feature_names'])}")
            
        except FileNotFoundError as e:
            print(f"❌ Error loading files: {e}")
            print("Please run train_model_fixed.py first")
            self.model = None
    
    def preprocess_input(self, input_data):
        """Preprocess input using label encoding"""
        # Create DataFrame from input
        input_df = pd.DataFrame([input_data])
        
        # Use label encoding for categorical variables
        input_encoded = input_df.copy()
        for col, encoder in self.preprocessor['label_encoders'].items():
            if col in input_encoded.columns:
                # Handle unseen labels
                if input_encoded[col].iloc[0] in encoder.classes_:
                    input_encoded[col] = encoder.transform([input_encoded[col].iloc[0]])
                else:
                    # Use most common class if unseen
                    input_encoded[col] = encoder.transform([encoder.classes_[0]])
        
        # Ensure correct column order
        input_encoded = input_encoded[self.preprocessor['feature_names']]
        
        return input_encoded
    
    def predict_yield(self, input_data):
        """Predict crop yield with fixed model"""
        try:
            # Preprocess input
            processed_data = self.preprocess_input(input_data)
            
            # Make prediction
            prediction = self.model.predict(processed_data)[0]
            
            return {
                'success': True,
                'predicted_yield': round(prediction, 1),
                'units': 'kg/hectare',
                'message': f"Expected yield for {input_data['Crop']} in {input_data['State']}"
            }
        
        except Exception as e:
            return {
                'success': False,
                'error': f"Prediction error: {str(e)}"
            }

def test_fixed_predictions():
    """Test the fixed predictor"""
    predictor = FixedYieldPredictor()
    
    test_cases = [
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
            'Fertilizer': 80,
            'Pesticide': 30,
            'Crop': 'Wheat',
            'State': 'Uttar Pradesh', 
            'Season': 'Rabi'
        },
        {
            'Crop_Year': 2019,
            'Annual_Rainfall': 1500,
            'Fertilizer': 200,
            'Pesticide': 80,
            'Crop': 'Cotton',
            'State': 'Gujarat',
            'Season': 'Summer'
        }
    ]
    
    print("🧪 TESTING FIXED PREDICTOR")
    print("=" * 50)
    
    for i, test_input in enumerate(test_cases, 1):
        result = predictor.predict_yield(test_input)
        
        if result['success']:
            print(f"✅ Test {i}: {result['message']}")
            print(f"   📈 Prediction: {result['predicted_yield']} {result['units']}")
        else:
            print(f"❌ Test {i}: {result['error']}")

if __name__ == "__main__":
    test_fixed_predictions()