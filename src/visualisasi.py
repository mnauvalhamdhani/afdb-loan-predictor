import matplotlib.pyplot as plt
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
df = pd.read_csv('../data/finance_clean.csv')
FITUR = ['Country_enc','Status_enc','Source of Financing_enc',
'Sovereign_enc','Year','Month','Avg','Median','Count']
X, y = df[FITUR], df['Commitment']
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = joblib.load('../models/model_terbaik.pkl')
y_pred = model.predict(X_test)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
# Grafik 1: Aktual vs Prediksi
ax1.scatter(y_test/1e6, y_pred/1e6, alpha=0.6)
ax1.plot([0,350],[0,350],'r--')
ax1.set_xlabel('Aktual (Juta UA)')
ax1.set_ylabel('Prediksi (Juta UA)')
ax1.set_title('Aktual vs Prediksi')
# Grafik 2: Feature Importance
imp = pd.Series(model.feature_importances_, index=FITUR).sort_values()
imp.plot(kind='barh', ax=ax2)
ax2.set_title('Fitur Paling Penting')
plt.tight_layout()
plt.savefig('../outputs/hasil_visualisasi.png', dpi=150)
print('Grafik tersimpan!')