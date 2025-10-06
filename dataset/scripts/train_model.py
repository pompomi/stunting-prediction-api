import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load train data
train_data = pd.read_csv('dataset/train_data.csv')
X_train = train_data[['Umur (bulan)', 'Jenis Kelamin', 'Tinggi Badan (cm)']]
y_train = train_data['Stunting']

# Train Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Simpan model
joblib.dump(model, 'dataset/random_forest_model.pkl')

print("Model Random Forest dilatih dan disimpan ke random_forest_model.pkl")
print(f"Feature importances: {model.feature_importances_}")