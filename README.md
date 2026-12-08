# 🏦 AfDB Loan Commitment Predictor

> **Model Machine Learning untuk memprediksi nilai komitmen pinjaman proyek sektor keuangan pada African Development Bank (AfDB) dalam satuan Unit of Account (U.A).**

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Pandas-Data%20Pipeline-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas" />
  <img src="https://img.shields.io/badge/Matplotlib-Visualisasi-11557C?style=for-the-badge" alt="Matplotlib" />
  <img src="https://img.shields.io/badge/Dataset-355%20Proyek%20(1972--2020)-2ea44f?style=for-the-badge" alt="Dataset" />
</p>

<p align="center">
  <a href="#-ringkasan-proyek">Ringkasan</a> •
  <a href="#-alur-pipeline-ml">Alur Pipeline</a> •
  <a href="#-hasil--visualisasi-model">Hasil Model</a> •
  <a href="#-eksplorasi-data--fitur">Eksplorasi Data</a> •
  <a href="#-cara-menjalankan">Cara Menjalankan</a> •
  <a href="#-roadmap">Roadmap</a>
</p>

---

## 📌 Ringkasan Proyek

Proyek ini membangun pipeline Machine Learning *end-to-end* menggunakan dataset proyek pembiayaan sektor keuangan **African Development Bank (`data/finance1.csv`)** untuk memprediksi besar nilai komitmen pinjaman (**`Commitment in U.A`**) berdasarkan negara tujuan, status proyek, sumber pendanaan, kategori *sovereign*, waktu mulai proyek, serta statistik historis komitmen per negara.

| Metrik / Informasi | Detail |
| :--- | :--- |
| **Algoritma Utama** | `RandomForestRegressor` (`n_estimators=200`, `random_state=42`) |
| **Target Prediksi** | `Commitment` (nilai komitmen pinjaman dalam satuan **U.A**) |
| **Total Data Mentah** | `355` baris proyek (`9` kolom) |
| **Data Valid Setelah Cleaning** | `336` baris (`47` negara / entitas multinasional, `1972–2020`) |
| **Perbandingan Skor $R^2$** | Random Forest (**`0.457`**) > Gradient Boosting (`0.412`) > Linear Regression (`0.232`) |

---

## 🔄 Alur Pipeline ML

Diagram berikut menggambarkan alur pemrosesan data hingga prediksi dari skrip di folder `src/`:

```mermaid
flowchart LR
    A["📄 data/finance1.csv<br/>(355 baris, 9 kolom)"] --> B["🧹 src/preprocessing.py<br/>Cleaning, Parse Tanggal,<br/>LabelEncoder & Agregasi Negara"]
    B --> C["💾 data/finance_clean.csv<br/>(336 baris valid, 9 fitur)"]
    C --> D["✂️ Train/Test Split<br/>80% Train / 20% Test"]
    D --> E["🌲 src/train_model.py<br/>RandomForestRegressor (200 trees)"]
    E --> F["📦 models/model_terbaik.pkl"]
    F --> G["📊 src/visualisasi.py<br/>Aktual vs Prediksi & Feature Importance"]
    F --> H["🎯 src/predict.py<br/>Inferensi Data Baru"]
```

---

## 📊 Hasil & Visualisasi Model

Grafik evaluasi di bawah ini merangkum perbandingan akurasi model, distribusi error prediksi, scatter plot nilai aktual vs prediksi, serta faktor yang paling memengaruhi besaran komitmen pinjaman:

<p align="center">
  <img src="outputs/hasil_model.png" alt="Analisis Model Prediksi Komitmen Pinjaman African Development Bank" width="900" />
</p>

<details>
<summary><b>📈 Klik untuk melihat ringkasan perbandingan performa & feature importance</b></summary>

### Perbandingan Performa Model ($R^2$ Score)

| Model | $R^2$ Score | Posisi |
| :--- | :---: | :--- |
| **Random Forest** | **`0.457`** | 🥇 Terbaik pada pengujian saat ini |
| **Gradient Boosting** | `0.412` | 🥈 Kompetitor terdekat |
| **Linear Regression** | `0.232` | 🥉 Baseline linier |

### Faktor Paling Berpengaruh (Feature Importance)

Berdasarkan grafik *Faktor Paling Berpengaruh terhadap Jumlah Pinjaman*:
1. **Tahun (`Year`)** & **Rata-rata Komitmen Negara (`Avg`)** menjadi kontributor terbesar.
2. **Bulan (`Month`)** dan **Sumber Dana (`Source of Financing_enc`)** menempati pengaruh menengah-atas.
3. **Sovereign**, **Median Komitmen (`Median`)**, **Status**, **Jumlah Proyek (`Count`)**, dan **Negara (`Country_enc`)** melengkapi konteks proyek.

</details>

---

## 🔍 Eksplorasi Data & Fitur

Klik panel di bawah untuk menelusuri statistik dataset `data/finance1.csv` dan daftar fitur yang digunakan saat pelatihan model.

<details>
<summary><b>🗂️ Klik untuk melihat statistik dataset (355 baris → 336 baris bersih)</b></summary>

* **Rentang Tahun Proyek:** `1972` – `2020`
* **Cakupan Wilayah:** `47` entitas unik (Top 5: `Multinational` 65, `Tunisia` 44, `Nigeria` 29, `Morocco` 25, `Egypt` 13)
* **Statistik Nilai Komitmen (U.A):**
  * Minimum: `49,735.11 U.A`
  * Median: `10,016,539.13 U.A`
  * Rata-rata: `31,448,198.32 U.A`
  * Maksimum: `354,160,321.29 U.A`
* **Distribusi Status Proyek (data bersih):**
  * `Completion`: `210`
  * `Implementation`: `95`
  * `Approved`: `26`
  * `Cancelled`: `5`
* **Sumber Pendanaan Teratas:**
  * `African Development Bank` (`224`), `African Development Fund` (`46`), `Fund for African Private Sector Assistance` (`27`), `Middle Income Countries Fund` (`16`), `Fragile States Facility` (`11`)

</details>

<details>
<summary><b>🧩 Klik untuk melihat 9 fitur input model (FITUR)</b></summary>

| No | Nama Fitur | Sumber / Transformasi |
| :-: | :--- | :--- |
| 1 | `Country_enc` | `LabelEncoder` dari kolom `Country` |
| 2 | `Status_enc` | `LabelEncoder` dari kolom `Status` |
| 3 | `Source of Financing_enc` | `LabelEncoder` dari kolom `Source of Financing` |
| 4 | `Sovereign_enc` | `LabelEncoder` dari kolom `Sovereign` (nilai kosong diisi `'Unknown'`) |
| 5 | `Year` | Ekstraksi tahun dari `Starting Date` |
| 6 | `Month` | Ekstraksi bulan dari `Starting Date` |
| 7 | `Avg` | Rata-rata `Commitment` historis per `Country` |
| 8 | `Median` | Median `Commitment` historis per `Country` |
| 9 | `Count` | Jumlah proyek historis per `Country` |

</details>

<details>
<summary><b>📁 Klik untuk melihat struktur folder repositori</b></summary>

```text
.
├── data/
│   └── finance1.csv             # Dataset mentah proyek keuangan AfDB
├── models/
│   └── visu                     # Direktori penyimpanan artefak model (.pkl)
├── notebooks/
│   └── 01_eksplorasi.ipynb      # Notebook eksplorasi data awal (EDA)
├── outputs/
│   └── hasil_model.png          # Grafik evaluasi 4-panel performa model
├── src/
│   ├── preprocessing.py         # Pembersihan data & feature engineering
│   ├── train_model.py           # Pelatihan RandomForestRegressor & evaluasi
│   ├── visualisasi.py           # Generator plot Aktual vs Prediksi & Feature Importance
│   └── predict.py               # Contoh inferensi prediksi komitmen pinjaman baru
├── .gitignore
└── README.md
```

</details>

---

## 🚀 Cara Menjalankan

> **Catatan:** Skrip di dalam folder `src/` menggunakan path relatif `../data/...`, `../models/...`, dan `../outputs/...`, sehingga perintah dijalankan dari dalam direktori `src/`.

<details>
<summary><b>1️⃣ Instalasi Dependensi</b></summary>

Pastikan Python 3.10+ sudah terpasang, lalu install pustaka yang dibutuhkan:

```bash
pip install pandas scikit-learn joblib matplotlib
```

</details>

<details>
<summary><b>2️⃣ Jalankan Pipeline secara Berurutan</b></summary>

```bash
cd src

# 1. Preprocessing data mentah -> data/finance_clean.csv
python preprocessing.py

# 2. Latih model Random Forest -> models/model_terbaik.pkl
python train_model.py

# 3. Buat visualisasi hasil -> outputs/hasil_visualisasi.png
python visualisasi.py

# 4. Jalankan contoh prediksi (studi kasus Tunisia, 2025)
python predict.py
```

</details>

<details>
<summary><b>3️⃣ Contoh Input Inferensi (`src/predict.py`)</b></summary>

```python
data_baru = pd.DataFrame([{
    'Country_enc': 42,             # Tunisia
    'Status_enc': 0,               # Approved
    'Source of Financing_enc': 0,  # African Development Bank
    'Sovereign_enc': 1,            # Sovereign
    'Year': 2025,
    'Month': 6,
    'Avg': 44099154,
    'Median': 18000000,
    'Count': 44
}])
```

</details>

---

## 🗺️ Roadmap

- [x] Eksplorasi dataset pinjaman African Development Bank (`notebooks/01_eksplorasi.ipynb`)
- [x] Pipeline preprocessing & agregasi statistik negara (`src/preprocessing.py`)
- [x] Pelatihan model `RandomForestRegressor` dan evaluasi komparatif (`outputs/hasil_model.png`)
- [x] Skrip visualisasi & contoh inferensi (`src/visualisasi.py`, `src/predict.py`)
- [ ] Menambahkan `requirements.txt` & perbaikan *target encoding* agar bebas kebocoran data (*data leakage*) saat split
- [ ] Eksperimen *hyperparameter tuning* / transformasi log pada target `Commitment` untuk meningkatkan skor $R^2$ di atas `0.70`
- [ ] Menyediakan antarmuka web interaktif (Streamlit / Gradio) untuk simulasi prediksi pinjaman

---

<p align="center">
  Dibuat oleh <a href="https://github.com/mnauvalhamdhani"><b>M. Nauval Hamdhani</b></a>
</p>
