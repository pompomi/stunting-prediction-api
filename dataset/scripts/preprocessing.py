import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv('dataset/data_balita.csv')

# Encode Jenis Kelamin
le_gender = LabelEncoder()
df['Jenis Kelamin'] = le_gender.fit_transform(df['Jenis Kelamin'])  # laki-laki=0, perempuan=1

# Siapkan target: Stunting = 1 jika 'stunted' atau 'severely stunted', else 0
df['Stunting'] = df['Status Gizi'].apply(lambda x: 1 if x in ['stunted', 'severely stunted'] else 0)

# Features: Umur, Jenis Kelamin, Tinggi Badan
X = df[['Umur (bulan)', 'Jenis Kelamin', 'Tinggi Badan (cm)']]
y = df['Stunting']

# Simpan data preprocessed
df.to_csv('dataset/data_preprocessed.csv', index=False)

print("Preprocessing selesai. Data disimpan ke data_preprocessed.csv")
print(f"Shape: {df.shape}")
print(f"Target distribution: {y.value_counts()}")