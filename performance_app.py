import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score

# --- 1. SET PAGE CONFIG (MUST BE FIRST) ---
st.set_page_config(
    page_title="Intertech Performance Analytics",
    page_icon="📈",
    layout="wide"
)

# --- 2. LOAD & PREPROCESS DATA ---
@st.cache_data
def load_data():
    df = pd.read_csv('StudentPerformance.csv')
    return df

@st.cache_resource
def train_model(df):
    data = df.copy()
    
    # Encode 'Extracurricular Activities'
    le = LabelEncoder()
    data['Extracurricular Activities'] = le.fit_transform(data['Extracurricular Activities'])
    
    X = data.drop('Performance Index', axis=1)
    y = data['Performance Index']
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Using Linear Regression for this dataset as relationships are often linear
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Calculate accuracy
    y_pred = model.predict(X_test)
    accuracy = r2_score(y_test, y_pred)
    
    return model, le, accuracy

try:
    df = load_data()
    model, encoder, model_accuracy = train_model(df)
except Exception as e:
    st.error(f"Error initializing system: {e}")
    st.stop()

# --- 3. SIDEBAR BRANDING ---
st.sidebar.title("Intertech ARD Systems")
st.sidebar.subheader("EdTech Division")
st.sidebar.markdown("---")
st.sidebar.metric("Model Accuracy (R²)", f"{model_accuracy*100:.1f}%")
st.sidebar.info("High accuracy indicates strong correlation between inputs and performance.")

# --- 4. MAIN INTERFACE ---
st.title("📈 Student Performance Indexer")
st.markdown("### Powered by **Intertech ARD Systems**")
st.write("Analyze historical data and predict future academic outcomes based on preparation metrics.")

tab1, tab2 = st.tabs(["📊 Data Insights", "🎯 Score Predictor"])

# TAB 1: INSIGHTS
with tab1:
    st.subheader("What drives performance?")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Scatter: Previous Scores vs Performance
        fig_prev = px.scatter(df.sample(1000), x='Previous Scores', y='Performance Index',
                              color='Hours Studied', title="Impact of Previous Scores & Study Time",
                              opacity=0.6)
        st.plotly_chart(fig_prev, use_container_width=True)
        
    with col2:
        # Box Plot: Extracurriculars
        fig_extra = px.box(df, x='Extracurricular Activities', y='Performance Index',
                           color='Extracurricular Activities',
                           title="Effect of Extracurricular Activities")
        st.plotly_chart(fig_extra, use_container_width=True)

    st.divider()
    
    col3, col4 = st.columns(2)
    
    with col3:
        # Bar: Question Papers vs Performance
        avg_papers = df.groupby('Sample Question Papers Practiced')['Performance Index'].mean().reset_index()
        fig_papers = px.bar(avg_papers, x='Sample Question Papers Practiced', y='Performance Index',
                            title="Benefit of Practicing Question Papers",
                            color='Performance Index', color_continuous_scale='Blues')
        st.plotly_chart(fig_papers, use_container_width=True)
        
    with col4:
        # Heatmap of Correlations
        corr = df.copy()
        corr['Extracurricular Activities'] = encoder.transform(corr['Extracurricular Activities'])
        fig_corr = px.imshow(corr.corr(), text_auto=True, title="Feature Correlation Matrix",
                             color_continuous_scale='RdBu_r')
        st.plotly_chart(fig_corr, use_container_width=True)

# TAB 2: PREDICTOR
with tab2:
    st.subheader("Calculate Your Performance Index")
    
    with st.form("calc_form"):
        c1, c2 = st.columns(2)
        
        with c1:
            hours = st.slider("Hours Studied (Daily)", 1, 10, 5)
            prev_score = st.number_input("Previous Exam Score", 0, 100, 75)
            extra = st.selectbox("Participates in Extracurriculars?", ["Yes", "No"])
            
        with c2:
            sleep = st.slider("Sleep Hours", 4, 10, 7)
            papers = st.number_input("Sample Papers Practiced", 0, 10, 3)
            
        submit = st.form_submit_button("Predict Index")
        
    if submit:
        # Encode Input
        extra_encoded = encoder.transform([extra])[0]
        
        # Prediction
        input_data = pd.DataFrame([[hours, prev_score, extra_encoded, sleep, papers]], 
                                  columns=['Hours Studied', 'Previous Scores', 'Extracurricular Activities', 'Sleep Hours', 'Sample Question Papers Practiced'])
        
        prediction = model.predict(input_data)[0]
        
        st.divider()
        
        # Display Result
        st.markdown(f"### Predicted Performance Index: **{prediction:.1f}**")
        
        # Visual Gauge
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = prediction,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Performance Meter"},
            gauge = {
                'axis': {'range': [0, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 40], 'color': "lightgray"},
                    {'range': [40, 75], 'color': "gray"},
                    {'range': [75, 100], 'color': "lightblue"}],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': prediction}}))
        
        st.plotly_chart(fig_gauge, use_container_width=True)
        
        if prediction > 85:
            st.success("Result: Excellent! You are on track for top-tier performance.")
        elif prediction > 60:
            st.info("Result: Good. A little more practice on sample papers could push you higher.")
        else:
            st.warning("Result: Needs Improvement. Focus on reviewing previous concepts and increasing study hours.")

# --- FOOTER ---
st.sidebar.markdown("---")
st.sidebar.write("**Intertech ARD Systems**")
st.sidebar.write("#intertechardsystems #jassim #roboverse")