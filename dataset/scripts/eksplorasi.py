import pandas as pd

# Eksplorasi dataset
file_path = 'dataset/data_balita.csv'
df = pd.read_csv(file_path)

# Tampilkan 5 baris pertama
display_head = df.head()

# Info struktur data
info = df.info()

# Statistik deskriptif
describe = df.describe(include='all')

# Cek missing values
missing = df.isnull().sum()

# Distribusi kolom (contoh: jenis kelamin, status stunting)
distribusi = {}
for col in df.columns:
    if df[col].dtype == 'object' or len(df[col].unique()) < 20:
        distribusi[col] = df[col].value_counts()

# Simpan hasil eksplorasi ke file
with open('c:/Users/Albani/Documents/PKM Amli 2025/Model/dataset/eksplorasi.txt', 'w', encoding='utf-8') as f:
    f.write('Head:\n')
    f.write(str(display_head))
    f.write('\n\nInfo:\n')
    f.write(str(info))
    f.write('\n\nDescribe:\n')
    f.write(str(describe))
    f.write('\n\nMissing Values:\n')
    f.write(str(missing))
    f.write('\n\nDistribusi Kolom:\n')
    for col, dist in distribusi.items():
        f.write(f'\n{col}:\n{dist}\n')
