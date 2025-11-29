import streamlit as st
import joblib
import pandas as pd
import numpy as np
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import time

# --- NLTK Setup ---
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

# --- Page Configuration ---
st.set_page_config(
    page_title="EmoSense AI | Intelligent Emotion Analyzer",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# --- Custom CSS ---
st.markdown("""
<style>
    /* Global Styles */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        font-family: 'Inter', sans-serif;
    }
    
    /* Typography */
    h1, h2, h3 {
        color: #f8fafc;
        font-weight: 700;
    }
    p {
        color: #cbd5e1;
    }
    
    /* Header */
    .main-header {
        text-align: center;
        padding: 2rem 0;
        margin-bottom: 2rem;
    }
    .main-header h1 {
        font-size: 3.5rem;
        background: linear-gradient(to right, #60a5fa, #a855f7, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .main-header p {
        font-size: 1.2rem;
        color: #94a3b8;
    }

    /* Text Area */
    .stTextArea textarea {
        background-color: #1e293b !important;
        color: #f1f5f9 !important;
        border: 2px solid #334155 !important;
        border-radius: 12px !important;
        font-size: 1.1rem;
        transition: border-color 0.3s ease;
    }
    .stTextArea textarea:focus {
        border-color: #8b5cf6 !important;
        box-shadow: 0 0 0 2px rgba(139, 92, 246, 0.2);
    }

    /* Buttons */
    .stButton button {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 50px;
        font-weight: 600;
        letter-spacing: 0.5px;
        transition: all 0.3s ease;
        width: 100%;
    }
    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px -10px rgba(99, 102, 241, 0.5);
    }

    /* Horizontal Scroll Container for Examples */
    .example-container {
        display: flex;
        overflow-x: auto;
        gap: 10px;
        padding-bottom: 10px;
        margin-bottom: 20px;
        scrollbar-width: thin;
        scrollbar-color: #475569 #1e293b;
    }
    .example-container::-webkit-scrollbar {
        height: 8px;
    }
    .example-container::-webkit-scrollbar-track {
        background: #1e293b;
    }
    .example-container::-webkit-scrollbar-thumb {
        background-color: #475569;
        border-radius: 4px;
    }
    
    /* Result Card */
    .result-card {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 24px;
        padding: 2.5rem;
        text-align: center;
        margin-top: 2rem;
        box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
        animation: fadeIn 0.5s ease-out;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .emotion-badge {
        display: inline-block;
        padding: 0.5rem 1.5rem;
        border-radius: 50px;
        font-size: 2.5rem;
        font-weight: 800;
        text-transform: capitalize;
        margin-bottom: 1rem;
        background: rgba(255, 255, 255, 0.05);
    }

    /* Footer */
    .footer {
        margin-top: 5rem;
        padding-top: 2rem;
        border-top: 1px solid #334155;
        text-align: center;
        color: #64748b;
    }
    .footer a {
        color: #8b5cf6;
        text-decoration: none;
        font-weight: 600;
        transition: color 0.2s;
    }
    .footer a:hover {
        color: #a855f7;
        text-decoration: underline;
    }
    
    /* Custom styling for st.pills to make them scrollable if needed (Streamlit's default wraps) */
    /* We will try to force nowrap on the internal container of st.pills if possible, 
       but since we can't easily target it, we rely on the user interface or a custom horizontal layout */
    div[data-testid="stPills"] > div {
        flex-wrap: nowrap !important;
        overflow-x: auto !important;
        padding-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# --- Helper Functions ---

@st.cache_resource
def load_model_resources():
    model = joblib.load('emotion_model.pkl')
    le = joblib.load('label_encoder.pkl')
    return model, le

def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = ''.join([i for i in text if not i.isdigit()])
    url_pattern = r'https?://\S+|www\.\S+'
    text = re.sub(url_pattern, '', text)
    html_pattern = r'<.*?>'
    text = re.sub(html_pattern, '', text)
    emoji_pattern = re.compile("["
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F700-\U0001F77F"
        "\U0001F780-\U0001F7FF"
        "\U0001F800-\U0001F8FF"
        "\U0001F900-\U0001F9FF"
        "\U0001FA00-\U0001FA6F"
        "\U0001FA70-\U0001FAFF"
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251"
        "]+", flags=re.UNICODE)
    text = emoji_pattern.sub(r'', text)
    stop_words = set(stopwords.words('english'))
    words = word_tokenize(text)
    cleaned = [i for i in words if i.lower() not in stop_words]
    return " ".join(cleaned)

# --- Main App Logic ---

# Initialize session state for input
if 'user_input' not in st.session_state:
    st.session_state.user_input = ""
if 'auto_analyze' not in st.session_state:
    st.session_state.auto_analyze = False

# Header
st.markdown("""
<div class="main-header">
    <h1>EmoSense AI</h1>
    <p>Advanced Natural Language Emotion Detection</p>
</div>
""", unsafe_allow_html=True)

# Examples Data
examples = [
    "I am absolutely thrilled about the new promotion!",
    "I feel so lonely and sad without her.",
    "This situation makes me incredibly angry and frustrated.",
    "I'm really worried about the upcoming exam results.",
    "Wow, I didn't expect to see you here!",
    "I deeply cherish the moments we spend together.",
    "The surprise party was completely unexpected!",
    "I am feeling very content and peaceful today."
]

# Input Section
st.markdown("### ✍️ Input Text")
user_text = st.text_area(
    "Enter your text here",
    value=st.session_state.user_input,
    height=150,
    placeholder="Type something or choose an example below...",
    label_visibility="collapsed"
)

# Examples Section (Horizontal Scroll)
st.markdown("### 💡 Try an Example")

# Using st.pills for a modern, selectable interface
# Note: st.pills is available in recent Streamlit versions. 
# If it fails, we fallback to columns.
try:
    selected_example = st.pills(
        "Example sentences",
        examples,
        selection_mode="single",
        label_visibility="collapsed",
        key="example_pills"
    )
    
    # If a pill is selected and it's different from current input, update it
    if selected_example and selected_example != st.session_state.user_input:
        st.session_state.user_input = selected_example
        st.session_state.auto_analyze = True
        st.rerun()
        
except AttributeError:
    # Fallback for older Streamlit versions
    st.warning("Please update Streamlit to see the interactive examples.")
    cols = st.columns(len(examples))
    for i, ex in enumerate(examples):
        with cols[i]:
            if st.button(f"Ex {i+1}", help=ex):
                st.session_state.user_input = ex
                st.session_state.auto_analyze = True
                st.rerun()

# Analyze Button
analyze_clicked = st.button("🔍 Analyze Emotion", use_container_width=True)

# Analysis Logic
if analyze_clicked or st.session_state.auto_analyze:
    if user_text:
        # Reset auto_analyze flag
        st.session_state.auto_analyze = False
        
        try:
            with st.spinner("Analyzing neural patterns..."):
                # Simulate a tiny delay for effect
                time.sleep(0.4)
                
                model, le = load_model_resources()
                cleaned_text = preprocess_text(user_text)
                
                # Prediction
                prediction_idx = model.predict([cleaned_text])[0]
                probabilities = model.predict_proba([cleaned_text])[0]
                emotion = le.inverse_transform([prediction_idx])[0]
                confidence = np.max(probabilities)
                
                # Color mapping for emotions
                emotion_colors = {
                    'joy': '#fbbf24',      # Amber
                    'sadness': '#60a5fa',  # Blue
                    'anger': '#f87171',    # Red
                    'fear': '#a78bfa',     # Purple
                    'love': '#f472b6',     # Pink
                    'surprise': '#34d399'  # Emerald
                }
                color = emotion_colors.get(emotion, '#94a3b8')
                
                # Result Display
                st.markdown(f"""
                <div class="result-card" style="border-top: 4px solid {color};">
                    <p style="text-transform: uppercase; letter-spacing: 2px; font-size: 0.9rem; margin-bottom: 0.5rem;">Detected Emotion</p>
                    <div class="emotion-badge" style="color: {color}; text-shadow: 0 0 20px {color}40;">
                        {emotion}
                    </div>
                    <div style="margin-top: 1rem;">
                        <span style="font-size: 1.1rem; color: #cbd5e1;">Confidence Score</span>
                        <div style="font-size: 2rem; font-weight: 700; color: #f8fafc;">
                            {confidence:.1%}
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Detailed Breakdown
                st.markdown("### 📊 Confidence Breakdown")
                
                probs_df = pd.DataFrame({
                    'Emotion': le.classes_,
                    'Probability': probabilities
                }).sort_values(by='Probability', ascending=False)
                
                for _, row in probs_df.iterrows():
                    emo = row['Emotion']
                    prob = row['Probability']
                    bar_color = emotion_colors.get(emo, '#64748b')
                    
                    col_lab, col_bar, col_val = st.columns([2, 5, 1])
                    with col_lab:
                        st.markdown(f"<div style='text-align: right; font-weight: 600; text-transform: capitalize;'>{emo}</div>", unsafe_allow_html=True)
                    with col_bar:
                        st.markdown(f"""
                        <div style="background-color: #334155; border-radius: 10px; height: 10px; width: 100%; margin-top: 8px;">
                            <div style="background-color: {bar_color}; width: {prob*100}%; height: 100%; border-radius: 10px; transition: width 0.5s;"></div>
                        </div>
                        """, unsafe_allow_html=True)
                    with col_val:
                        st.markdown(f"<div style='font-size: 0.9rem; color: #94a3b8;'>{prob:.1%}</div>", unsafe_allow_html=True)

        except FileNotFoundError:
            st.error("⚠️ Model files not found. Please ensure the model is trained.")
        except Exception as e:
            st.error(f"⚠️ An error occurred: {str(e)}")
    else:
        if analyze_clicked:
            st.warning("Please enter some text to analyze.")

# Footer
st.markdown("""
<div class="footer">
    <p>Designed & Developed with ❤️ by <a href="https://www.google.com/search?q=Omkar+Chebale" target="_blank">Omkar Chebale</a></p>
    <p style="font-size: 0.8rem; margin-top: 0.5rem;">Powered by Scikit-learn & Streamlit</p>
</div>
""", unsafe_allow_html=True)
