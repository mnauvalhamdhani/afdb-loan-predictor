import joblib
import pandas as pd
# Load model yang sudah dilatih
model = joblib.load('../models/model_terbaik.pkl')
# Contoh prediksi — sesuaikan dengan data baru
data_baru = pd.DataFrame([{
'Country_enc': 42, # kode angka untuk Tunisia
'Status_enc': 0, # 0 = Approved
'Source of Financing_enc': 0, # African Development Bank
'Sovereign_enc': 1, # 1 = Sovereign
'Year': 2025,
'Month': 6,
'Avg': 44099154, # rata-rata komitmen Tunisia
'Median': 18000000,
'Count': 44
}])
# Lakukan prediksi
prediksi = model.predict(data_baru)
print(f'Prediksi Komitmen: {prediksi[0]:,.0f}')
hasil = model.predict(data_baru)
print(f'Prediksi komitmen pinjaman: UA {hasil[0]:,.0f}')