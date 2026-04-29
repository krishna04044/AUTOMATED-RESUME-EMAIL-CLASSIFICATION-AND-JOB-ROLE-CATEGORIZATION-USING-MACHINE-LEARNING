import streamlit as st
import torch
import pytesseract
from PIL import Image
import numpy as np
import json
import os
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import pandas as pd

# Import your models
from bilstm_resume_detector import BiLSTMResumeDetector
from classify_resumes_han import HANResumeClassifier
from resume_preprocessor import extract_text_from_image, preprocess_text

# Set page config
st.set_page_config(
    page_title="AI Resume Classifier | Smart Recruitment",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'About': "AI-Powered 2-Stage Resume Classification System"
    }
)

# Professional CSS
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');
    
    * {
        font-family: 'Poppins', sans-serif;
    }
    
    /* Force horizontal text orientation globally */
    * {
        writing-mode: horizontal-tb !important;
        text-orientation: mixed !important;
    }
    
    /* Ensure minimum column width */
    div[data-testid="column"] {
        min-width: 300px !important;
    }
    
    /* Streamlit markdown containers should not constrain width */
    div[data-testid="column"] > div > div[data-testid="stMarkdownContainer"] {
        width: 100% !important;
        min-width: 300px !important;
    }
    
    /* Prevent text wrapping issues */
    h1, h2, h3, h4, h5, h6, p, span, div {
        word-break: normal !important;
        overflow-wrap: normal !important;
    }
    
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    }
    
    .main .block-container {
        padding: 2rem 3rem;
        max-width: 1600px;
    }
    
    h1, h2, h3 {
        color: white !important;
        font-weight: 700 !important;
    }
    
    p, label, .stMarkdown {
        color: rgba(255, 255, 255, 0.9) !important;
    }
    
    /* Hero Card */
    .hero-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 3rem;
        border-radius: 25px;
        box-shadow: 0 20px 60px rgba(102, 126, 234, 0.4);
        margin-bottom: 2rem;
        text-align: center;
        animation: fadeInDown 0.8s ease;
    }
    
    @keyframes fadeInDown {
        from {
            opacity: 0;
            transform: translateY(-30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    /* Glass Card */
    .glass-card {
        background: rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 20px;
        padding: 2rem;
        margin: 1.5rem 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.2);
        transition: all 0.4s ease;
    }
    
    .glass-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 48px rgba(102, 126, 234, 0.3);
    }
    
    /* Result Cards */
    .success-card {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 2.5rem;
        border-radius: 20px;
        text-align: center;
        box-shadow: 0 10px 40px rgba(56, 239, 125, 0.4);
        animation: scaleIn 0.5s cubic-bezier(0.68, -0.55, 0.265, 1.55);
    }
    
    .reject-card {
        background: linear-gradient(135deg, #F857A6 0%, #FF5858 100%);
        padding: 2.5rem;
        border-radius: 20px;
        text-align: center;
        box-shadow: 0 10px 40px rgba(248, 87, 166, 0.4);
        animation: scaleIn 0.5s cubic-bezier(0.68, -0.55, 0.265, 1.55);
    }
    
    @keyframes scaleIn {
        from {
            opacity: 0;
            transform: scale(0.8);
        }
        to {
            opacity: 1;
            transform: scale(1);
        }
    }
    
    .metric-box {
        background: rgba(102, 126, 234, 0.15);
        border: 2px solid rgba(102, 126, 234, 0.3);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        transition: all 0.3s ease;
        min-height: 150px;
        display: block !important;
        width: 100% !important;
        overflow: hidden;
    }
    
    .metric-box:hover {
        border-color: #667eea;
        background: rgba(102, 126, 234, 0.25);
    }
    
    .metric-box h1, .metric-box p, .metric-box div, .metric-box * {
        display: block !important;
        writing-mode: horizontal-tb !important;
        text-orientation: mixed !important;
        white-space: normal !important;
        word-wrap: break-word !important;
        width: 100% !important;
        margin-left: auto !important;
        margin-right: auto !important;
        word-break: keep-all !important;
        text-align: center !important;
    }
    
    /* File Uploader */
    [data-testid="stFileUploader"] {
        background: rgba(255, 255, 255, 0.05);
        border: 3px dashed rgba(102, 126, 234, 0.6);
        border-radius: 20px;
        padding: 3rem;
        transition: all 0.3s ease;
    }
    
    [data-testid="stFileUploader"]:hover {
        border-color: #667eea;
        background: rgba(102, 126, 234, 0.1);
        transform: scale(1.02);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 15px !important;
        padding: 1rem 3rem !important;
        font-size: 1.1rem !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 1px;
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.5) !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px) scale(1.05) !important;
        box-shadow: 0 10px 35px rgba(102, 126, 234, 0.7) !important;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1rem;
        background: rgba(255, 255, 255, 0.05);
        padding: 0.75rem;
        border-radius: 20px;
    }
    
    .stTabs [data-baseweb="tab"] {
        padding: 1rem 2rem;
        border-radius: 15px;
        color: rgba(255, 255, 255, 0.7);
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.5);
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
        border-right: 2px solid rgba(102, 126, 234, 0.2);
    }
    
    [data-testid="stSidebar"] .stMarkdown {
        color: rgba(255, 255, 255, 0.9) !important;
    }
    
    /* Success/Info Messages */
    .stSuccess {
        background: rgba(56, 239, 125, 0.1);
        border: 1px solid rgba(56, 239, 125, 0.3);
        border-radius: 15px;
        color: #38ef7d !important;
    }
    
    .stInfo {
        background: rgba(102, 126, 234, 0.1);
        border: 1px solid rgba(102, 126, 234, 0.3);
        border-radius: 15px;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 15px;
        font-weight: 600;
        color: white !important;
    }
    
    .streamlit-expanderHeader:hover {
        background: rgba(102, 126, 234, 0.2);
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        font-size: 2.5rem !important;
        font-weight: 800 !important;
        color: #667eea !important;
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 12px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(0, 0, 0, 0.2);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #667eea, #764ba2);
        border-radius: 10px;
    }
    
    /* Remove branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Image styling */
    [data-testid="stImage"] {
        border-radius: 15px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        border: 2px solid rgba(255, 255, 255, 0.1);
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'classifier' not in st.session_state:
    st.session_state.classifier = None
    st.session_state.results = []

@st.cache_resource
def load_models():
    """Load models with caching"""
    with st.spinner("🔄 Loading AI models..."):
        classifier = HANResumeClassifier(model_path='models/han_model.pt')
    return classifier

def create_confidence_gauge(confidence, title="Confidence"):
    """Create modern gauge chart"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=confidence * 100,
        title={'text': title, 'font': {'size': 20, 'color': 'white', 'family': 'Poppins'}},
        number={'suffix': "%", 'font': {'size': 56, 'color': 'white', 'family': 'Poppins', 'weight': 'bold'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 2, 'tickcolor': "white"},
            'bar': {'color': "#38ef7d", 'thickness': 0.75},
            'bgcolor': "rgba(0,0,0,0.2)",
            'borderwidth': 3,
            'bordercolor': "rgba(255,255,255,0.2)",
            'steps': [
                {'range': [0, 50], 'color': 'rgba(248, 87, 166, 0.3)'},
                {'range': [50, 75], 'color': 'rgba(255, 193, 7, 0.3)'},
                {'range': [75, 100], 'color': 'rgba(56, 239, 125, 0.3)'}
            ],
            'threshold': {
                'line': {'color': "#667eea", 'width': 6},
                'thickness': 0.9,
                'value': 90
            }
        }
    ))
    fig.update_layout(
        height=350,
        margin=dict(l=20, r=20, t=80, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        font={'color': 'white', 'family': 'Poppins'}
    )
    return fig

def create_top_predictions_chart(predictions):
    """Create modern bar chart"""
    if not predictions:
        return None
    
    categories = [p['category'].replace('_', ' ').title() for p in predictions[:5]][::-1]
    confidences = [p['confidence'] * 100 for p in predictions[:5]][::-1]
    
    colors = ['#667eea', '#764ba2', '#f093fb', '#8e54e9', '#4facfe']
    
    fig = go.Figure(go.Bar(
        y=categories,
        x=confidences,
        orientation='h',
        marker=dict(
            color=colors,
            line=dict(color='rgba(255,255,255,0.3)', width=2)
        ),
        text=[f"{c:.1f}%" for c in confidences],
        textposition='outside',
        textfont=dict(size=14, color='white', family='Poppins', weight='bold'),
        hovertemplate='<b>%{y}</b><br>%{x:.2f}%<extra></extra>'
    ))
    
    fig.update_layout(
        title={
            'text': "Top 5 Predictions",
            'font': {'size': 22, 'color': 'white', 'family': 'Poppins', 'weight': 'bold'}
        },
        xaxis=dict(
            title="Confidence (%)",
            range=[0, 110],
            gridcolor='rgba(255,255,255,0.1)',
            color='white'
        ),
        yaxis=dict(color='white'),
        height=400,
        margin=dict(l=20, r=80, t=80, b=40),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': 'white', 'family': 'Poppins'}
    )
    
    return fig

def display_stage1_result(stage1_data, is_resume):
    """Display Stage 1 results"""
    if not stage1_data:
        return
    
    confidence = stage1_data.get('confidence', 0.0)
    score = stage1_data.get('score', 'N/A')
    reasons = stage1_data.get('reasons', [])
    
    # Convert confidence from decimal to percentage
    confidence_pct = confidence * 100
    
    st.markdown("### 🛡️ Stage 1: Resume Detection")
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Main verdict card - full width
    if is_resume:
        st.markdown(f"""
            <div class="success-card">
                <h2 style="color:white;margin:0;font-size:2rem;">✅ RESUME DETECTED</h2>
                <h1 style="color:white;font-size:4rem;margin:1rem 0;font-weight:800;">{confidence_pct:.1f}%</h1>
                <p style="color:white;font-size:1.3rem;margin:0;">Validation Score: {score}</p>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
            <div class="reject-card">
                <h2 style="color:white;margin:0;font-size:2rem;">❌ NOT A RESUME</h2>
                <h1 style="color:white;font-size:4rem;margin:1rem 0;font-weight:800;">{confidence_pct:.1f}%</h1>
                <p style="color:white;font-size:1.3rem;margin:0;">Validation Score: {score}</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Metrics in columns below - show actual detection values
    features = stage1_data.get('features', {})
    if features:
        col1, col2 = st.columns(2, gap="large")
        
        bilstm_conf = features.get('probability', 0.0) * 100
        keyword_matches = features.get('keyword_matches', 0)
        
        with col1:
            st.markdown(f"""
                <div class="metric-box">
                    <div style="display:block;width:100%;text-align:center;">
                        <div style="color:#667eea;font-size:3rem;font-weight:800;margin-bottom:1rem;display:block;">{bilstm_conf:.1f}%</div>
                        <div style="color:rgba(255,255,255,0.9);font-size:1.1rem;font-weight:600;display:block;">BiLSTM Confidence</div>
                    </div>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
                <div class="metric-box">
                    <div style="display:block;width:100%;text-align:center;">
                        <div style="color:#38ef7d;font-size:3rem;font-weight:800;margin-bottom:1rem;display:block;">{keyword_matches}</div>
                        <div style="color:rgba(255,255,255,0.9);font-size:1.1rem;font-weight:600;display:block;">Keywords Matched</div>
                    </div>
                </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
    
    with st.expander("📊 View Validation Details"):
        reasons_text = '\n'.join(reasons) if isinstance(reasons, list) else str(reasons)
        st.code(reasons_text, language=None)

def display_stage2_result(result):
    """Display Stage 2 results"""
    st.markdown("### 🎯 Stage 2: Job Classification")
    st.markdown("<br>", unsafe_allow_html=True)
    
    category = result['predicted_category']
    confidence = result['confidence'] * 100
    predictions = result.get('top_3_predictions', [])
    
    formatted_predictions = []
    for pred in predictions:
        formatted_predictions.append({
            'category': pred.get('category', 'unknown'),
            'confidence': pred.get('confidence', 0)
        })
    
    # Category card - full width
    st.markdown(f"""
        <div class="glass-card" style="text-align:center;padding:3rem;">
            <h3 style="color:#667eea;margin:0;font-size:1.5rem;font-weight:600;">📋 PREDICTED CATEGORY</h3>
            <h1 style="color:white;font-size:3.5rem;margin:1.5rem 0;font-weight:800;letter-spacing:2px;">
                {category.upper().replace('_', ' ')}
            </h1>
            <h2 style="color:#38ef7d;font-size:3rem;margin:0;font-weight:700;">{confidence:.2f}%</h2>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Charts in columns
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        fig_gauge = create_confidence_gauge(confidence / 100)
        st.plotly_chart(fig_gauge, use_container_width=True)
    
    with col2:
        if formatted_predictions:
            fig_bar = create_top_predictions_chart(formatted_predictions)
            if fig_bar:
                st.plotly_chart(fig_bar, use_container_width=True)

def process_resume(uploaded_file, classifier):
    """Process a resume"""
    try:
        image = Image.open(uploaded_file)
        
        with st.spinner("🔍 Extracting text..."):
            if image.mode != 'RGB':
                image = image.convert('RGB')
            extracted_text = pytesseract.image_to_string(image, lang='eng')
        
        if not extracted_text.strip():
            return {'status': 'error', 'message': 'No text extracted'}
        
        with st.spinner("📝 Preprocessing..."):
            preprocessed_text = preprocess_text(extracted_text)
        
        with st.spinner("🤖 Classifying..."):
            resume_data = {
                'filename': uploaded_file.name,
                'extracted_text': extracted_text,
                'preprocessed_text': preprocessed_text
            }
            result = classifier.classify_resume(resume_data, return_attention=False, use_stage1=True)
        
        return {
            'status': 'success',
            'filename': uploaded_file.name,
            'extracted_text': extracted_text,
            'result': result,
            'image': image
        }
    except Exception as e:
        return {'status': 'error', 'message': str(e)}

def main():
    # Hero Section
    st.markdown("""
        <div class="hero-card">
            <h1 style="color:white;font-size:3.5rem;margin:0;">🤖 AI Resume Classifier</h1>
            <p style="color:white;font-size:1.3rem;margin-top:1rem;opacity:0.9;">
                Advanced 2-Stage Classification • 37 Job Categories • Hybrid Validation
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("<h2 style='text-align:center;color:#667eea;'>⚙️ System Status</h2>", unsafe_allow_html=True)
        
        if st.session_state.classifier is None:
            st.session_state.classifier = load_models()
            st.success("✅ Models Ready")
        
        device = '🎮 GPU Accelerated' if torch.cuda.is_available() else '💻 CPU Mode'
        st.info(f"**Device:** {device}")
        
        st.markdown("---")
        st.markdown("### 📖 Quick Guide")
        st.markdown("""
        1. **Upload** resume images
        2. **Click** Start Classification
        3. **View** detailed results
        4. **Download** JSON report
        """)
        
        st.markdown("---")
        st.markdown("### 📊 System Info")
        col1, col2 = st.columns(2)
        col1.metric("Categories", "37")
        col2.metric("Stages", "2")
    
    # Main Tabs
    tab1, tab2, tab3 = st.tabs(["📤 Upload & Classify", "📊 Results", "ℹ️ Info"])
    
    with tab1:
        st.markdown("""
            <div class="glass-card" style="text-align:center;">
                <h2 style="color:white;margin:0;">📁 Upload Resume Images</h2>
                <p style="color:rgba(255,255,255,0.8);margin-top:0.5rem;">
                    Supports PNG, JPG, JPEG • Max 200MB per file
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        uploaded_files = st.file_uploader(
            "Choose files",
            type=['png', 'jpg', 'jpeg'],
            accept_multiple_files=True,
            label_visibility="collapsed"
        )
        
        if uploaded_files:
            st.success(f"✅ {len(uploaded_files)} file(s) uploaded")
            
            st.markdown("<br>", unsafe_allow_html=True)
            col1, col2, col3 = st.columns([2, 3, 2])
            with col2:
                if st.button("🚀 START CLASSIFICATION", type="primary", use_container_width=True):
                    st.session_state.results = []
                    
                    for uploaded_file in uploaded_files:
                        st.markdown("<hr style='border:2px solid rgba(102,126,234,0.3);margin:3rem 0;'>", unsafe_allow_html=True)
                        
                        st.markdown(f"""
                            <div class="glass-card" style="text-align:center;padding:2rem;">
                                <h2 style="color:#667eea;margin:0;">📄 {uploaded_file.name}</h2>
                            </div>
                        """, unsafe_allow_html=True)
                        
                        st.markdown("<br>", unsafe_allow_html=True)
                        
                        # Display image centered
                        col_left, col_center, col_right = st.columns([1, 2, 1])
                        with col_center:
                            st.image(Image.open(uploaded_file), use_container_width=True, caption="Uploaded Resume")
                        
                        st.markdown("<br>", unsafe_allow_html=True)
                        
                        # Process resume
                        result = process_resume(uploaded_file, st.session_state.classifier)
                        
                        if result['status'] == 'error':
                            st.error(f"❌ {result['message']}")
                            continue
                        
                        st.session_state.results.append(result)
                        
                        is_resume = result['result'].get('is_likely_resume', False)
                        stage1_data = result['result'].get('stage1_detection', {})
                        
                        # Display results full width
                        display_stage1_result(stage1_data, is_resume)
                        
                        if is_resume:
                            st.markdown("<br><br>", unsafe_allow_html=True)
                            display_stage2_result(result['result'])
                    
                    st.markdown("<br><br>", unsafe_allow_html=True)
                    st.balloons()
                    st.success("🎉 All files processed successfully!")
    
    with tab2:
        st.markdown("### 📊 Classification History")
        
        if not st.session_state.results:
            st.info("No results yet. Process some resumes first!")
        else:
            col1, col2, col3, col4 = st.columns(4)
            total = len(st.session_state.results)
            valid = sum(1 for r in st.session_state.results if r['result'].get('is_likely_resume', False))
            
            col1.metric("Total Processed", total)
            col2.metric("Valid Resumes", valid)
            col3.metric("Rejected", total - valid)
            col4.metric("Success Rate", f"{(valid/total*100):.1f}%")
            
            st.markdown("---")
            
            results_data = []
            for r in st.session_state.results:
                result = r['result']
                is_resume = result.get('is_likely_resume', False)
                
                results_data.append({
                    'Filename': r['filename'],
                    'Status': '✅ Resume' if is_resume else '❌ Not Resume',
                    'Category': result.get('predicted_category', 'N/A').replace('_', ' ').title(),
                    'Confidence': f"{result.get('confidence', 0)*100:.2f}%"
                })
            
            st.dataframe(pd.DataFrame(results_data), use_container_width=True)
    
    with tab3:
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
                ### 🎯 About
                
                Advanced AI system for automatic resume classification.
                
                **Stage 1:** BiLSTM Resume Detector
                - Hybrid validation system
                - Neural network + keyword matching
                - Filters non-resume documents
                
                **Stage 2:** HAN Classifier
                - Hierarchical attention network
                - 37 job categories
                - Contextual understanding
            """)
        
        with col2:
            st.markdown("""
                ### 🚀 Features
                
                - **GPU Accelerated** processing
                - **Multi-file** batch upload
                - **OCR Technology** text extraction
                - **Real-time** classification
                - **Interactive** visualizations
                - **Export** results as JSON
                
                ### 🛠️ Tech Stack
                
                PyTorch • Streamlit • Plotly • Tesseract
            """)

if __name__ == "__main__":
    main()
