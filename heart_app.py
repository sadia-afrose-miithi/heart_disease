import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Heart Health AI Analyzer",
    page_icon="❤️",
    layout="wide"
)

# --- LOADING DATA & TRAINING MODEL ---
@st.cache_resource
def load_and_train():
    # আপনার আপলোড করা ফাইলের নাম এখানে দেওয়া হয়েছে
    file_name = 'heart_statlog_cleveland_hungary_final.csv'
    df = pd.read_csv(file_name)
    
    X = df.drop('target', axis=1)
    y = df['target']
    
    # মডেল ট্রেইনিং
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    return model, df

model, raw_df = load_and_train()
dataset_means = raw_df.mean()

# --- SIDEBAR INPUTS ---
st.sidebar.header("📋 রোগীর তথ্য ইনপুট দিন")

def get_user_input():
    age = st.sidebar.slider("বয়স (Age)", 20, 80, 50)
    sex = st.sidebar.selectbox("লিঙ্গ (Sex)", options=[1, 0], format_func=lambda x: 'পুরুষ' if x==1 else 'মহিলা')
    cp = st.sidebar.selectbox("বুকের ব্যথার ধরন (Chest Pain Type)", options=[1, 2, 3, 4])
    trestbps = st.sidebar.number_input("রক্তচাপ (Resting BP)", 80, 200, 120)
    chol = st.sidebar.number_input("কোলেস্টেরল (Cholesterol)", 100, 600, 200)
    fbs = st.sidebar.selectbox("সুগার > ১২০ (Fasting BS)", [0, 1])
    restecg = st.sidebar.selectbox("ECG রেজাল্ট", [0, 1, 2])
    thalach = st.sidebar.slider("সর্বোচ্চ হার্ট রেট", 60, 220, 150)
    exang = st.sidebar.selectbox("ব্যায়ামের সময় ব্যথা হয়?", [0, 1])
    oldpeak = st.sidebar.slider("Oldpeak", 0.0, 6.0, 1.0)
    slope = st.sidebar.selectbox("ST Slope", [1, 2, 3])
    
    user_data = {
        'age': age, 'sex': sex, 'chest pain type': cp, 'resting bp s': trestbps,
        'cholesterol': chol, 'fasting blood sugar': fbs, 'resting ecg': restecg,
        'max heart rate': thalach, 'exercise angina': exang, 'oldpeak': oldpeak,
        'ST slope': slope
    }
    return pd.DataFrame(user_data, index=[0])

input_df = get_user_input()

# --- MAIN UI ---
st.title("❤️ Heart Disease AI Diagnostic Tool")
st.write(f"ব্যবহৃত ডাটা ফাইল: `{ 'heart_statlog_cleveland_hungary_final.csv' }`")

col1, col2 = st.columns([1.5, 1])

with col1:
    st.subheader("আপনার ডাটা বনাম গড় ডাটা")
    features = ['age', 'resting bp s', 'cholesterol', 'max heart rate']
    fig = go.Figure()
    fig.add_trace(go.Bar(name='আপনার ইনপুট', x=features, y=input_df[features].values[0], marker_color='#FF4B4B'))
    fig.add_trace(go.Bar(name='গড় মান (Average)', x=features, y=dataset_means[features].values, marker_color='#BDC3C7'))
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("ফলাফল (Result)")
    if st.button("চেক করুন (Check Heart Health)"):
        prediction = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0][1] * 100
        
        if prediction == 1:
            st.error(f"### ঝুঁকি রয়েছে! (Risk Detected)")
            st.write(f"সম্ভাবনা: **{prob:.1f}%**")
        else:
            st.success(f"### আপনি সুস্থ আছেন! (Normal)")
            st.write(f"ঝুঁকির সম্ভাবনা মাত্র: **{prob:.1f}%**")

st.info("দ্রষ্টব্য: এটি শুধুমাত্র প্রজেক্টের উদ্দেশ্যে তৈরি। যেকোনো শারীরিক সমস্যায় বিশেষজ্ঞ ডাক্তারের পরামর্শ নিন।")