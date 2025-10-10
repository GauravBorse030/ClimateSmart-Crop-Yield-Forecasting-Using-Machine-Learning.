import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import pickle
import warnings
warnings.filterwarnings('ignore')

class CropYieldPredictor:
    def __init__(self):
        self.model = None
        self.preprocessor = {}
        
    def load_data(self, file_path):
        """Load and prepare the dataset"""
        print("📊 Loading data...")
        self.df = pd.read_csv(file_path)
        
        # Basic cleaning (from the notebook)
        self.df['Crop'] = self.df['Crop'].str.title()
        self.df['State'] = self.df['State'].str.title()
        self.df['Season'] = self.df['Season'].str.title()
        
        # Remove problematic year if exists
        if 2020 in self.df['Crop_Year'].values:
            self.df = self.df[self.df['Crop_Year'] != 2020]
            
        return self.df
    
    def prepare_features(self):
        """Prepare features for modeling"""
        print("🔧 Preparing features...")
        
        # Create a copy and drop columns that cause data leakage
        df_clean = self.df.drop(['Area', 'Production'], axis=1, errors='ignore')
        
        # Separate features and target
        X = df_clean.drop('Yield', axis=1)
        y = df_clean['Yield']
        
        # Handle categorical variables
        categorical_cols = X.select_dtypes(include=['object']).columns
        X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
        
        # Convert boolean to int
        bool_cols = X_encoded.select_dtypes(include=['bool']).columns
        X_encoded[bool_cols] = X_encoded[bool_cols].astype(int)
        
        # Store feature names for later use
        self.feature_names = X_encoded.columns.tolist()
        
        return X_encoded, y
    
    def train_model(self, test_size=0.2, random_state=42):
        """Train the prediction model"""
        print("🤖 Training model...")
        
        X, y = self.prepare_features()
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Train Random Forest (best performer from analysis)
        self.model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X_train, y_train)
        
        # Evaluate model
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)
        
        print(f"✅ Model trained successfully!")
        print(f"📈 Training R² Score: {train_score:.3f}")
        print(f"📊 Testing R² Score: {test_score:.3f}")
        
        # Store preprocessing info
        self.preprocessor = {
            'feature_names': self.feature_names,
            'categorical_columns': self.df.select_dtypes(include=['object']).columns.tolist()
        }
        
        return train_score, test_score
    
    def save_model(self, model_path='models/best_model.pkl', preprocessor_path='models/preprocessor.pkl'):
        """Save the trained model and preprocessor"""
        import os
        os.makedirs('models', exist_ok=True)
        
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        
        with open(preprocessor_path, 'wb') as f:
            pickle.dump(self.preprocessor, f)
        
        print(f"💾 Model saved to {model_path}")
        print(f"💾 Preprocessor saved to {preprocessor_path}")

    

# Run the training
if __name__ == "__main__":
    predictor = CropYieldPredictor()
    
    # Load your data (update path as needed)
    df = predictor.load_data('crop_yield.csv')
    
    # Train the model
    train_score, test_score = predictor.train_model()
    
    # Save for later use
    predictor.save_model()