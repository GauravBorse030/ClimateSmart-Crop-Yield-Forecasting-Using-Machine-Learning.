import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# Example: climate dataset (Date, Rainfall, Temp, Humidity, Yield)
data = pd.read_csv("climate_crop_data.csv")

# Select features & target
features = data[['Rainfall', 'Temperature', 'Humidity']].values
target = data['Yield'].values.reshape(-1, 1)

# Normalize
scaler_x = MinMaxScaler()
features_scaled = scaler_x.fit_transform(features)

scaler_y = MinMaxScaler()
target_scaled = scaler_y.fit_transform(target)

# Create sequences (lookback = 12 months)
def create_sequences(X, y, time_steps=12):
    Xs, ys = [], []
    for i in range(len(X) - time_steps):
        Xs.append(X[i:i+time_steps])
        ys.append(y[i+time_steps])
    return np.array(Xs), np.array(ys)

X, y = create_sequences(features_scaled, target_scaled, 12)

# Train-Test split
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# LSTM Model
model = Sequential()
model.add(LSTM(64, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])))
model.add(Dropout(0.2))
model.add(LSTM(32))
model.add(Dropout(0.2))
model.add(Dense(1))  # output = predicted yield

model.compile(optimizer='adam', loss='mse')
history = model.fit(X_train, y_train, epochs=50, batch_size=16,
                    validation_split=0.1, verbose=1)

# Predictions
y_pred = model.predict(X_test)
y_pred_rescaled = scaler_y.inverse_transform(y_pred)
y_test_rescaled = scaler_y.inverse_transform(y_test)

# Evaluation
print("RMSE:", np.sqrt(mean_squared_error(y_test_rescaled, y_pred_rescaled)))
print("MAE:", mean_absolute_error(y_test_rescaled, y_pred_rescaled))
print("R²:", r2_score(y_test_rescaled, y_pred_rescaled))

# Plot
plt.plot(y_test_rescaled, label="Actual Yield")
plt.plot(y_pred_rescaled, label="Predicted Yield")
plt.legend()
plt.title("LSTM Climate-Smart Crop Yield Forecasting")
plt.show()
