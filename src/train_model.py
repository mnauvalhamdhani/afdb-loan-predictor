import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
# Muat data bersih
df = pd.read_csv('../data/finance_clean.csv')
# Pilih fitur dan target
FITUR = ['Country_enc','Status_enc','Source of Financing_enc',
'Sovereign_enc','Year','Month','Avg','Median','Count']
X = df[FITUR]
y = df['Commitment']
# Split data 80/20
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42)
# Latih model
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
# Evaluasi
y_pred = model.predict(X_test)
print(f'R2 Score : {r2_score(y_test, y_pred):.4f}')
print(f'MAE : UA {mean_absolute_error(y_test, y_pred):,.0f}')
# Simpan model
joblib.dump(model, '../models/model_terbaik.pkl')
print('Model tersimpan di models/model_terbaik.pkl')