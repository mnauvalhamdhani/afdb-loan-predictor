import pandas as pd
from sklearn.preprocessing import LabelEncoder
def preprocess(filepath):
df = pd.read_csv(filepath, encoding='latin1')
# Bersihkan kolom target
df['Commitment'] = df['Commitment in U.A'].str.replace(',','').astype(float)
# Ekstrak tahun dan bulan
df['Starting Date'] = pd.to_datetime(df['Starting Date'], format='%d %b %Y',
errors='coerce')
df['Year'] = df['Starting Date'].dt.year
df['Month'] = df['Starting Date'].dt.month
# Hapus baris kosong
df = df.dropna(subset=['Commitment','Country','Status','Year','Month'])
# Encode kolom kategori
for col in ['Country','Status','Source of Financing','Sovereign']:
le = LabelEncoder()
df[col+'_enc'] = le.fit_transform(df[col].fillna('Unknown'))
# Tambah statistik per negara
stats =
df.groupby('Country')['Commitment'].agg(['mean','median','count']).reset_index()
stats.columns = ['Country','Avg','Median','Count']
df = df.merge(stats, on='Country', how='left')
# Simpan hasil
df.to_csv('../data/finance_clean.csv', index=False)
print(f'Selesai! {len(df)} baris data bersih tersimpan.')
return df
if __name__ == '__main__':
preprocess('../data/finance1.csv')