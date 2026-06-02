import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Set halaman web
st.set_page_config(page_title="Customer Churn Prediction", layout="centered")

st.title("📊 Aplikasi Prediksi Churn Pelanggan")
st.write("Aplikasi ini memprediksi apakah seorang pelanggan akan berhenti berlangganan (Churn) atau Tetap Setia.")

# Memuat model, scaler, dan kolom fitur yang sudah dilatih sebelumnya
@st.cache_resource
def load_assets():
    model = joblib.load('best_churn_model.joblib')
    scaler = joblib.load('scaler_churn.joblib')
    features = joblib.load('feature_columns.joblib')
    return model, scaler, features

try:
    model, scaler, feature_columns = load_assets()
    
    st.subheader("Masukkan Data Pelanggan Baru:")
    
    # Membuat Form Input untuk User (Fitur Utama)
    age = st.slider("Umur Pelanggan", 18, 80, 35)
    total_spent = st.number_input("Total Pengeluaran (Total Spent)", min_value=0.0, value=500.0)
    avg_order_value = st.number_input("Rata-rata Nilai Order (Avg Order Value)", min_value=0.0, value=50.0)
    lifetime_value = st.number_input("Lifetime Value (LTV)", min_value=0.0, value=1500.0)
    delivery_delay_days = st.slider("Jumlah Hari Keterlambatan Pengiriman", 0, 30, 2)
    satisfaction_score = st.slider("Skor Kepuasan (1-5)", 1, 5, 4)
    
    # Tombol Prediksi
    if st.button("Prediksi Status Pelanggan"):
        # Membuat template data sesuai dengan format X awal
        input_data = pd.DataFrame(0, index=[0], columns=feature_columns)
        
        # Mengisi nilai berdasarkan input user di form web
        if 'age' in input_data.columns: input_data['age'] = age
        if 'total_spent' in input_data.columns: input_data['total_spent'] = total_spent
        if 'avg_order_value' in input_data.columns: input_data['avg_order_value'] = avg_order_value
        if 'lifetime_value' in input_data.columns: input_data['lifetime_value'] = lifetime_value
        if 'delivery_delay_days' in input_data.columns: input_data['delivery_delay_days'] = delivery_delay_days
        if 'satisfaction_score' in input_data.columns: input_data['satisfaction_score'] = satisfaction_score
        
        # Standarisasi data input menggunakan scaler
        input_scaled = scaler.transform(input_data)
        
        # Melakukan prediksi menggunakan model
        prediction = model.predict(input_scaled)
        prediction_proba = model.predict_proba(input_scaled)[0][1]
        
        # Menampilkan Hasil Akhir ke Layar Web
        st.subheader("Hasil Analisis Model:")
        if prediction[0] == 1:
            st.error(f"⚠️ Peringatan: Pelanggan BERPOTENSI CHURN (Berhenti Berlangganan)! Risiko Churn: {prediction_proba*100:.2f}%")
        else:
            st.success(f"✅ Aman: Pelanggan Diprediksi TETAP SETIA (Retention). Kemungkinan Churn: {prediction_proba*100:.2f}%")

except FileNotFoundError:
    st.error("Error: File model (.joblib) tidak ditemukan di folder ini. Pastikan Anda sudah mengunduhnya dari Notebook.")