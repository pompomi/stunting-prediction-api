from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load('dataset/models/random_forest_model.pkl')

gender_mapping = {'perempuan': 0, 'laki-laki': 1}

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    umur = data.get('umur')
    jenis_kelamin = data.get('jenis_kelamin').lower()
    tinggi_badan = data.get('tinggi_badan')

    if not all([umur, jenis_kelamin, tinggi_badan]):
        return jsonify({'error': 'Input tidak lengkap'}), 400
    
    if jenis_kelamin not in gender_mapping:
        return jsonify({'error': 'Jenis kelamin tidak valid (perempuan/laki-laki)'}), 400

    jenis_kelamin_encoded = gender_mapping[jenis_kelamin]
    input_data = pd.DataFrame({
        'Umur (bulan)': [umur],
        'Jenis Kelamin': [jenis_kelamin_encoded],
        'Tinggi Badan (cm)': [tinggi_badan]
    })

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]
    
    result = {
        'prediksi': 'Resiko stunting' if prediction == 1 else 'Tidak resiko stunting',
        'probabilitas_stunting': round(probability, 2)
    }

    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True)