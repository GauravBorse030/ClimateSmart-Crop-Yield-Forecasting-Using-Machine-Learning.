import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder
import pickle
import json
import warnings
warnings.filterwarnings('ignore')

class FixedCropYieldPredictor:
    def __init__(self):
        self.model = None
        self.preprocessor = {}
        self.available_options = {}
        self.label_encoders = {}
        
    def load_data(self, file_path='crop_yield_cleaned.csv'):
        """Load and prepare the cleaned dataset"""
        print("📊 Loading cleaned data...")
        self.df = pd.read_csv(file_path)
        
        # Basic cleaning
        self.df['Crop'] = self.df['Crop'].str.title()
        self.df['State'] = self.df['State'].str.title()
        self.df['Season'] = self.df['Season'].str.title()
        
        # Remove problematic year if exists
        if 2020 in self.df['Crop_Year'].values:
            self.df = self.df[self.df['Crop_Year'] != 2020]
        
        print(f"✅ Loaded {len(self.df)} records")
        print(f"✅ Yield range: {self.df['Yield'].min():.1f} - {self.df['Yield'].max():.1f} kg/hectare")
        
        self.extract_available_options()
        return self.df
    
    def extract_available_options(self):
        """Extract all unique values for dropdown menus"""
        print("📝 Extracting available options...")
        
        self.available_options = {
            'crops': sorted(self.df['Crop'].unique().tolist()),
            'states': sorted(self.df['State'].unique().tolist()),
            'seasons': sorted(self.df['Season'].unique().tolist()),
            'min_year': int(self.df['Crop_Year'].min()),
            'max_year': int(self.df['Crop_Year'].max()),
            'rainfall_range': {
                'min': float(self.df['Annual_Rainfall'].min()),
                'max': float(self.df['Annual_Rainfall'].max()),
                'avg': float(self.df['Annual_Rainfall'].mean())
            },
            'fertilizer_range': {
                'min': float(self.df['Fertilizer'].min()),
                'max': float(self.df['Fertilizer'].max()),
                'avg': float(self.df['Fertilizer'].mean())
            },
            'pesticide_range': {
                'min': float(self.df['Pesticide'].min()),
                'max': float(self.df['Pesticide'].max()),
                'avg': float(self.df['Pesticide'].mean())
            }
        }
        
        print(f"✅ Found {len(self.available_options['crops'])} crops, "
              f"{len(self.available_options['states'])} states, "
              f"{len(self.available_options['seasons'])} seasons")
    
    def prepare_features_balanced(self):
        """Prepare features using label encoding to avoid one-hot dominance"""
        print("🔧 Preparing features with balanced encoding...")
        
        # Create a copy and drop columns that cause data leakage
        df_clean = self.df.drop(['Area', 'Production'], axis=1, errors='ignore')
        
        # Separate features and target
        X = df_clean.drop('Yield', axis=1)
        y = df_clean['Yield']
        
        # Use Label Encoding instead of One-Hot for high-cardinality categories
        X_encoded = X.copy()
        categorical_cols = X.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(X[col])
            self.label_encoders[col] = le
            print(f"   Encoded {col}: {len(le.classes_)} categories")
        
        self.feature_names = X_encoded.columns.tolist()
        
        print(f"✅ Final feature set: {len(self.feature_names)} features")
        print(f"   Features: {self.feature_names}")
        
        return X_encoded, y
    
    def train_balanced_model(self, test_size=0.2, random_state=42):
        """Train model with balanced feature importance"""
        print("🤖 Training balanced model...")
        
        X, y = self.prepare_features_balanced()
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=X['Crop']  # Stratify by crop
        )
        
        print(f"📊 Training set: {X_train.shape[0]} samples")
        print(f"📊 Testing set: {X_test.shape[0]} samples")
        
        # Train Random Forest with balanced parameters
        self.model = RandomForestRegressor(
            n_estimators=150,
            max_depth=20,
            min_samples_split=10,
            min_samples_leaf=4,
            max_features=0.8,  # Use subset of features
            bootstrap=True,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X_train, y_train)
        
        # Evaluate model
        train_predictions = self.model.predict(X_train)
        test_predictions = self.model.predict(X_test)
        
        train_score = r2_score(y_train, train_predictions)
        test_score = r2_score(y_test, test_predictions)
        
        train_rmse = np.sqrt(mean_squared_error(y_train, train_predictions))
        test_rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
        
        print(f"✅ Model trained successfully!")
        print(f"📈 Training R² Score: {train_score:.4f}")
        print(f"📊 Testing R² Score: {test_score:.4f}")
        print(f"📈 Training RMSE: {train_rmse:.2f} kg/hectare")
        print(f"📊 Testing RMSE: {test_rmse:.2f} kg/hectare")
        
        # Analyze predictions
        unique_train_preds = len(np.unique(train_predictions))
        unique_test_preds = len(np.unique(test_predictions))
        
        print(f"🔢 Unique training predictions: {unique_train_preds}")
        print(f"🔢 Unique test predictions: {unique_test_preds}")
        
        # Feature importance analysis
        self.analyze_feature_importance(X)
        
        # Store preprocessing info
        self.preprocessor = {
            'feature_names': self.feature_names,
            'categorical_columns': list(self.label_encoders.keys()),
            'label_encoders': self.label_encoders
        }
        
        return train_score, test_score
    
    def analyze_feature_importance(self, X):
        """Analyze and display feature importance"""
        if hasattr(self.model, 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print("\n🔝 FEATURE IMPORTANCE ANALYSIS:")
            print("Top 10 features:")
            for i, row in feature_importance.head(10).iterrows():
                print(f"  {row['feature']}: {row['importance']:.4f}")
            
            # Check for dominance
            top_feature_importance = feature_importance.iloc[0]['importance']
            if top_feature_importance > 0.5:
                print(f"⚠️  WARNING: {feature_importance.iloc[0]['feature']} dominates with {top_feature_importance:.1%} importance")
            
            # Check if features are balanced
            balanced_threshold = 0.1
            balanced_features = feature_importance[feature_importance['importance'] > balanced_threshold]
            print(f"✅ Features with >{balanced_threshold} importance: {len(balanced_features)}")
    
    def save_model(self, model_path='models/best_model_fixed.pkl', 
                   preprocessor_path='models/preprocessor_fixed.pkl',
                   options_path='models/available_options_fixed.json'):
        """Save the trained model, preprocessor, and available options"""
        import os
        os.makedirs('models', exist_ok=True)
        
        # Save model
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        
        # Save preprocessor (including label encoders)
        with open(preprocessor_path, 'wb') as f:
            pickle.dump(self.preprocessor, f)
        
        # Save available options as JSON
        with open(options_path, 'w') as f:
            json.dump(self.available_options, f, indent=2)
        
        print(f"💾 Model saved to {model_path}")
        print(f"💾 Preprocessor saved to {preprocessor_path}")
        print(f"💾 Available options saved to {options_path}")

# Run the training
if __name__ == "__main__":
    predictor = FixedCropYieldPredictor()
    
    # Load cleaned data
    df = predictor.load_data('crop_yield_cleaned.csv')
    
    # Train the balanced model
    train_score, test_score = predictor.train_balanced_model()
    
    # Save for later use
    predictor.save_model()
    
    print(f"\n🎉 MODEL READY FOR PREDICTIONS!")
    print(f"📊 Expected yield range: {df['Yield'].min():.0f} - {df['Yield'].max():.0f} kg/hectare")