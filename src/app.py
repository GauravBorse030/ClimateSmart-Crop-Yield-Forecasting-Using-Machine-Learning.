from flask import Flask, render_template, request, jsonify
import pandas as pd
from predict import YieldPredictor
import os

app = Flask(__name__)
predictor = YieldPredictor()

# Available options for dropdowns
CROP_OPTIONS = ['Rice', 'Wheat', 'Maize', 'Cotton', 'Sugarcane', 'Groundnut']
STATE_OPTIONS = ['Punjab', 'Maharashtra', 'Karnataka', 'Tamil Nadu', 'Uttar Pradesh', 'Gujarat']
SEASON_OPTIONS = ['Kharif', 'Rabi', 'Whole Year', 'Summer', 'Winter']

@app.route('/')
def home():
    return render_template('index.html', 
                         crops=CROP_OPTIONS, 
                         states=STATE_OPTIONS, 
                         seasons=SEASON_OPTIONS)

@app.route('/predict', methods=['POST'])
def predict():
    try:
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
        
        if result['success']:
            return render_template('index.html',
                                prediction_text=f"🌾 Predicted Yield: {result['predicted_yield']} {result['units']}",
                                crops=CROP_OPTIONS,
                                states=STATE_OPTIONS,
                                seasons=SEASON_OPTIONS,
                                success=True)
        else:
            return render_template('index.html',
                                prediction_text=f"❌ Error: {result['error']}",
                                crops=CROP_OPTIONS,
                                states=STATE_OPTIONS,
                                seasons=SEASON_OPTIONS,
                                success=False)
    
    except Exception as e:
        return render_template('index.html',
                            prediction_text=f"❌ Error: {str(e)}",
                            crops=CROP_OPTIONS,
                            states=STATE_OPTIONS,
                            seasons=SEASON_OPTIONS,
                            success=False)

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