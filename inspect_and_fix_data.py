import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def comprehensive_data_analysis(file_path):
    """Comprehensive analysis of the dataset"""
    print("🔍 COMPREHENSIVE DATA ANALYSIS")
    print("=" * 60)
    
    # Load data
    df = pd.read_csv(file_path)
    
    print("📊 BASIC INFO:")
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    print("\n🎯 TARGET VARIABLE (Yield) ANALYSIS:")
    print(f"Min: {df['Yield'].min():.4f}")
    print(f"Max: {df['Yield'].max():.4f}")
    print(f"Mean: {df['Yield'].mean():.4f}")
    print(f"Std: {df['Yield'].std():.4f}")
    print(f"Unique values: {df['Yield'].nunique()}")
    
    # Check if yield needs scaling
    if df['Yield'].max() < 10:
        print("⚠️  YIELD IS TOO SMALL - likely needs scaling up")
        suggested_scale = 1000 / df['Yield'].max()
        print(f"💡 Suggested scaling factor: {suggested_scale:.0f}x")
    
    print("\n📈 NUMERICAL FEATURES ANALYSIS:")
    numerical_cols = ['Annual_Rainfall', 'Fertilizer', 'Pesticide', 'Area', 'Production', 'Yield']
    for col in numerical_cols:
        if col in df.columns:
            print(f"\n{col}:")
            print(f"  Min: {df[col].min():.2f}")
            print(f"  Max: {df[col].max():.2f}")
            print(f"  Mean: {df[col].mean():.2f}")
            print(f"  Std: {df[col].std():.2f}")
            
            # Check for unrealistic values
            if col == 'Yield' and df[col].max() < 10:
                print(f"  ⚠️  UNREALISTIC: Yield should be in 1000s kg/hectare")
            if col == 'Fertilizer' and df[col].max() > 10000:
                print(f"  ⚠️  UNREALISTIC: Fertilizer too high")
            if col == 'Pesticide' and df[col].max() > 10000:
                print(f"  ⚠️  UNREALISTIC: Pesticide too high")
    
    print("\n🌾 CATEGORICAL FEATURES ANALYSIS:")
    categorical_cols = ['Crop', 'State', 'Season']
    for col in categorical_cols:
        if col in df.columns:
            unique_vals = df[col].nunique()
            print(f"{col}: {unique_vals} unique values")
            print(f"  Top 5: {df[col].value_counts().head(5).to_dict()}")
    
    print("\n🔍 CHECKING FOR COCONUT DOMINANCE:")
    coconut_data = df[df['Crop'] == 'Coconut']
    if len(coconut_data) > 0:
        print(f"📌 Coconut records: {len(coconut_data)} ({len(coconut_data)/len(df)*100:.1f}%)")
        print(f"📌 Average Coconut yield: {coconut_data['Yield'].mean():.4f}")
        print(f"📌 Average other crops yield: {df[df['Crop'] != 'Coconut']['Yield'].mean():.4f}")
    
    # Check correlation
    print("\n📊 CORRELATION ANALYSIS:")
    numerical_df = df.select_dtypes(include=[np.number])
    if 'Yield' in numerical_df.columns:
        correlation = numerical_df.corr()['Yield'].sort_values(ascending=False)
        print("Correlation with Yield:")
        for feature, corr in correlation.items():
            if feature != 'Yield' and abs(corr) > 0.1:
                print(f"  {feature}: {corr:.3f}")
    
    return df

def fix_data_issues(df):
    """Fix the identified data issues"""
    print("\n🔧 FIXING DATA ISSUES")
    print("=" * 60)
    
    df_fixed = df.copy()
    
    # 1. FIX YIELD SCALING (most critical issue)
    print("\n1. 🔄 FIXING YIELD SCALING:")
    current_max = df_fixed['Yield'].max()
    if current_max < 10:
        scale_factor = 1000  # Scale to realistic kg/hectare range
        df_fixed['Yield'] = df_fixed['Yield'] * scale_factor
        print(f"   Scaled Yield by {scale_factor}x: {current_max:.4f} → {df_fixed['Yield'].max():.1f}")
    
    # 2. FIX FERTILIZER AND PESTICIDE SCALING
    print("\n2. 🔄 FIXING FERTILIZER AND PESTICIDE:")
    for col in ['Fertilizer', 'Pesticide']:
        if col in df_fixed.columns:
            current_max = df_fixed[col].max()
            if current_max > 1000:
                scale_factor = 0.001  # Convert to kg/hectare
                df_fixed[col] = df_fixed[col] * scale_factor
                print(f"   Scaled {col} by {scale_factor}x: {current_max:.1f} → {df_fixed[col].max():.1f}")
    
    # 3. HANDLE COCONUT DOMINANCE
    print("\n3. 🌴 HANDLING COCONUT DOMINANCE:")
    coconut_count = len(df_fixed[df_fixed['Crop'] == 'Coconut'])
    total_count = len(df_fixed)
    coconut_percentage = (coconut_count / total_count) * 100
    
    if coconut_percentage > 20:  # If Coconut dominates the dataset
        print(f"   Coconut represents {coconut_percentage:.1f}% of data")
        print("   ⚠️  Consider balancing the dataset or feature engineering")
    
    # 4. REMOVE EXTREME OUTLIERS
    print("\n4. 🗑️  REMOVING EXTREME OUTLIERS:")
    original_len = len(df_fixed)
    
    # Remove yield outliers (beyond 3 standard deviations)
    yield_mean = df_fixed['Yield'].mean()
    yield_std = df_fixed['Yield'].std()
    lower_bound = yield_mean - 3 * yield_std
    upper_bound = yield_mean + 3 * yield_std
    
    df_fixed = df_fixed[(df_fixed['Yield'] >= lower_bound) & (df_fixed['Yield'] <= upper_bound)]
    
    removed_count = original_len - len(df_fixed)
    print(f"   Removed {removed_count} extreme outliers ({removed_count/original_len*100:.1f}%)")
    
    print(f"\n✅ FINAL DATASET: {len(df_fixed)} records")
    print(f"✅ Yield range: {df_fixed['Yield'].min():.1f} - {df_fixed['Yield'].max():.1f} kg/hectare")
    
    return df_fixed

def save_cleaned_data(df, output_path='crop_yield_cleaned.csv'):
    """Save the cleaned dataset"""
    df.to_csv(output_path, index=False)
    print(f"\n💾 Cleaned data saved to: {output_path}")
    return output_path

if __name__ == "__main__":
    # Analyze original data
    df_original = comprehensive_data_analysis('crop_yield.csv')
    
    # Fix data issues
    df_cleaned = fix_data_issues(df_original)
    
    # Save cleaned data
    cleaned_file = save_cleaned_data(df_cleaned)
    
    print(f"\n🎉 NEXT STEPS:")
    print(f"1. Update train_model.py to use: '{cleaned_file}'")
    print(f"2. Run: python train_model.py")
    print(f"3. Run: python app.py")