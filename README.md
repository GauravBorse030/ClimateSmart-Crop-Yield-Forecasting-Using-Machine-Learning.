# 🌱 Climate Smart Crop Yield Forecasting Using Machine Learning
A Machine Learning–based system to predict crop yield using climate and soil parameters, enabling data-driven, climate-resilient agriculture.

## 📌 Project Overview
Climate change has introduced significant uncertainty in agricultural productivity. Traditional crop yield estimation methods—based on manual surveys and historical averages—are often inaccurate, slow, and unable to adapt to real-time climate variability.

This project proposes a Climate Smart Crop Yield Forecasting System that leverages machine learning regression models to accurately predict crop yield using climatic and soil parameters such as rainfall, temperature, humidity, and soil nutrients (N, P, K).

The system acts as a decision-support tool for farmers, agricultural officers, and policymakers to improve planning, reduce risk, and promote sustainable agriculture.

## 🎯 Objectives
Predict crop yield accurately using machine learning models

Analyze the impact of climate and soil parameters on crop productivity

Reduce dependency on manual and subjective yield estimation

Support climate-smart agricultural planning

Provide a scalable and user-friendly predictive system

## 🧠 Machine Learning Models Used

The following regression algorithms were evaluated:

Linear Regression

Random Forest Regressor

Decision Tree Regressor

Gradient Boosting Regressor

XGBoost (optional)

📊 Best Performing Model:
Gradient Boosting Regressor, due to its ability to capture complex non-linear relationships between climate variables and crop yield.

## 📂 Dataset Description

The dataset includes the following attributes:

🌧 Rainfall

🌡 Temperature

💧 Humidity

🧪 Soil Nutrients (Nitrogen, Phosphorus, Potassium)

🌱 Crop Type

🌾 Fertilizer Usage

📅 Season

Data Sources:

Kaggle

## 🖥️ Technology Stack
Programming & ML

Python

pandas, NumPy

scikit-learn

XGBoost

joblib / pickle

Web Framework

Streamlit (preferred) / Flask

Development Tools

Google Colab (model training)

VS Code (app development)

## 🧪 Model Evaluation Metrics

Models were evaluated using:

R² Score

Mean Absolute Error (MAE)

Root Mean Square Error (RMSE)

These metrics ensured reliable comparison and selection of the best-performing model.

## 🚀 Features

✅ Real-time crop yield prediction

✅ Simple & user-friendly interface (no login required)

✅ Climate-aware and data-driven forecasting

✅ Supports farmers, researchers, and policymakers

✅ Scalable and extensible architecture

architecture

## 🖼️ User Interface Highlights

Input parameters through dropdowns & sliders

Instant prediction results

Clear yield interpretation messages

Responsive design for mobile & desktop

## 🏗️ Implementation Modules
### Module 1: User Interface

Built using Streamlit / HTML-CSS-JS

Collects climate and soil parameters

Displays predicted crop yield

### Module 2: Backend & Model Interaction

Data preprocessing & feature encoding

ML model loading from .pkl file

Real-time prediction logic

## 🧾 Hardware & Software Requirements
### Hardware

RAM: 4 GB (Minimum), 8 GB (Recommended)

Storage: 250 GB HDD / 500 GB SSD

### Software

Python 3.x

Web Browser (Chrome, Firefox, Edge)

## 📈 Future Enhancements

Integration with real-time weather APIs

Satellite imagery & IoT sensor support

Mobile app deployment

Advanced deep learning models (LSTM)

Multi-language farmer support

## 👨‍💻 Project Team

Nileshwari Prakash Girase

Disha Rajendra Nikumbh

Gaurav Bhojraj Borse

Tushar Sanjay Patil

🎓 Department of Computer Science & Engineering (Data Science)
🏫 R. C. Patel Institute of Technology, Shirpur

## 📚 References

Key research papers and journals are listed in the project bibliography, including IEEE Access, Computers & Electronics in Agriculture, and Applied Soft Computing.

## ⭐ Conclusion

This project demonstrates how machine learning and data science can transform traditional agriculture into a climate-smart, predictive, and sustainable system. By reducing uncertainty and improving accuracy, the model supports informed decision-making and strengthens food security.
