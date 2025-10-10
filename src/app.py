from flask import Flask, render_template, request, jsonify
import pandas as pd
from predict import YieldPredictor
import os
import json

app = Flask(__name__)
predictor = YieldPredictor()

@app.route('/')
def home():
    """Main page with dropdown forms"""
    try:
        # Get available options from the trained model
        options = predictor.get_available_options()
        
        # Set default values based on dataset averages
        default_values = {
            'year': options.get('max_year', 2023),
            'rainfall': options.get('rainfall_range', {}).get('avg', 1200),
            'fertilizer': options.get('fertilizer_range', {}).get('avg', 100),
            'pesticide': options.get('pesticide_range', {}).get('avg', 50)
        }
        
        return render_template('index.html', 
                             crops=options.get('crops', []),
                             states=options.get('states', []),
                             seasons=options.get('seasons', []),
                             min_year=options.get('min_year', 2000),
                             max_year=options.get('max_year', 2023),
                             default_values=default_values)
    
    except Exception as e:
        return render_template('error.html', 
                             error_message=f"Error loading options: {str(e)}. Please train the model first.")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get available options for validation
        options = predictor.get_available_options()
        
        # Get form data
        input_data = {
            'Crop_Year': int(request.form['year']),
            'Annual_Rainfall': float(request.form['rainfall']),
            'Fertilizer': float(request.form['fertilizer']),
            'Pesticide': float(request.form['pesticide']),
            'Crop': request.form['crop'],
            'State': request.form['state'],
            'Season': request.form['season']
        }
        
        # Get prediction
        result = predictor.predict_yield(input_data)
        
        # Default values for re-rendering
        default_values = {
            'year': input_data['Crop_Year'],
            'rainfall': input_data['Annual_Rainfall'],
            'fertilizer': input_data['Fertilizer'],
            'pesticide': input_data['Pesticide']
        }
        
        if result['success']:
            return render_template('index.html',
                                prediction_text=f"🌾 Predicted Yield: {result['predicted_yield']} {result['units']}",
                                crops=options.get('crops', []),
                                states=options.get('states', []),
                                seasons=options.get('seasons', []),
                                default_values=default_values,
                                selected_crop=input_data['Crop'],
                                selected_state=input_data['State'],
                                selected_season=input_data['Season'],
                                success=True)
        else:
            return render_template('index.html',
                                prediction_text=f"❌ Error: {result['error']}",
                                crops=options.get('crops', []),
                                states=options.get('states', []),
                                seasons=options.get('seasons', []),
                                default_values=default_values,
                                selected_crop=input_data['Crop'],
                                selected_state=input_data['State'],
                                selected_season=input_data['Season'],
                                success=False)
    
    except Exception as e:
        options = predictor.get_available_options()
        return render_template('index.html',
                            prediction_text=f"❌ Error: {str(e)}",
                            crops=options.get('crops', []),
                            states=options.get('states', []),
                            seasons=options.get('seasons', []),
                            success=False)

@app.route('/api/options')
def api_options():
    """API endpoint to get available options"""
    try:
        options = predictor.get_available_options()
        return jsonify(options)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for programmatic access"""
    try:
        data = request.get_json()
        result = predictor.predict_yield(data)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)