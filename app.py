
import streamlit as st
import pickle
import re
import nltk
from nltk.tokenize import word_tokenize

# Page configuration
st.set_page_config(
    page_title="Language Identification System",
    page_icon="globe",
    layout="centered"
)

# Download NLTK data
@st.cache_resource
def download_nltk_data():
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
        nltk.download('punkt_tab')

download_nltk_data()

# Load model and vectorizer
@st.cache_resource
def load_model():
    with open('best_model.pkl', 'rb') as f:
        best_model_info = pickle.load(f)

    model = best_model_info['model']
    feature_type = best_model_info['feature_type']
    model_name = best_model_info['model_name']
    accuracy = best_model_info['accuracy']

    if feature_type == 'BoW':
        with open('bow_vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
    elif feature_type == 'TF-IDF':
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
    else:
        with open('char_vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)

    return model, vectorizer, feature_type, model_name, accuracy

# Preprocessing functions
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def normalize_sheng_slang(text):
    slang_mappings = {
        'sasa': 'sasa', 'mambo': 'mambo', 'vipi': 'vipi', 'poa': 'poa', 'fiti': 'fiti',
        'wasee': 'wasee', 'madarasa': 'madarasa', 'beshte': 'beshte', 'buda': 'buda',
        'mzeiya': 'mzeiya', 'mob': 'mob', 'half': 'half', 'fulla': 'fulla',
        'chapaa': 'chapaa', 'chapo': 'chapo', 'kula': 'kula', 'piga': 'piga',
        'tembea': 'tembea', 'tugi': 'tugi', 'levu': 'levu'
    }
    for slang, standard in slang_mappings.items():
        text = re.sub(r'\b' + re.escape(slang) + r'\b', standard, text, flags=re.IGNORECASE)
    return text

def predict_language(text, model, vectorizer, feature_type):
    # Preprocess
    text = preprocess_text(text)
    text = normalize_sheng_slang(text)

    # Transform using appropriate vectorizer
    text_vectorized = vectorizer.transform([text])

    # Predict
    prediction = model.predict(text_vectorized)[0]

    # Get prediction probabilities if available
    try:
        probabilities = model.predict_proba(text_vectorized)[0]
        classes = model.classes_
        confidence = {classes[i]: probabilities[i] for i in range(len(classes))}
    except:
        confidence = None

    return prediction, confidence

# Language display names
language_info = {
    'english': {'display': 'English', 'color': '#4CAF50'},
    'swahili': {'display': 'Swahili', 'color': '#2196F3'},
    'sheng': {'display': 'Sheng', 'color': '#FF9800'},
    'luo': {'display': 'Luo (Dholuo)', 'color': '#9C27B0'}
}

# UI Design
st.markdown("""
    <style>
    .main-title {
        text-align: center;
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 20px;
    }
    .subtitle {
        text-align: center;
        color: #666;
        margin-bottom: 30px;
    }
    .result-card {
        padding: 20px;
        border-radius: 10px;
        margin-top: 20px;
        text-align: center;
        animation: fadeIn 0.5s ease-in;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .stTextArea textarea {
        font-size: 16px;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">Language Identification System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Detect Swahili, English, Sheng, and Luo (Dholuo) from short text</div>', unsafe_allow_html=True)

# Load model
try:
    model, vectorizer, feature_type, model_name, accuracy = load_model()
    st.success(f"Model loaded successfully. Using {model_name} with {accuracy*100:.1f} percent accuracy")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Input section
st.markdown("### Enter Text Below")
text_input = st.text_area(
    "Type or paste a sentence to identify its language:",
    placeholder="Example: Niko soko leo",
    height=120
)

# Language info expander
with st.expander("About Supported Languages"):
    st.markdown("""
    - Swahili - Bantu language, official language of Tanzania and Kenya
    - English - Official language of Kenya
    - Sheng - Urban slang mixing Swahili, English, and local languages
    - Luo (Dholuo) - Nilotic language spoken by Luo people in Kenya
    """)

# Example sentences
st.markdown("### Try These Examples")
col1, col2, col3, col4 = st.columns(4)

examples = {
    'Swahili': 'Niko soko leo',
    'English': 'I am going to the market today',
    'Sheng': 'Wacha tuende base',
    'Luo': 'An gi tich matek'
}

with col1:
    if st.button("Swahili"):
        text_input = examples['Swahili']
with col2:
    if st.button("English"):
        text_input = examples['English']
with col3:
    if st.button("Sheng"):
        text_input = examples['Sheng']
with col4:
    if st.button("Luo"):
        text_input = examples['Luo']

# Prediction button
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_button = st.button("Identify Language", use_container_width=True)

# Make prediction
if predict_button and text_input:
    if len(text_input.strip()) < 3:
        st.warning("Please enter at least 3 characters for accurate detection.")
    else:
        with st.spinner("Analyzing text..."):
            prediction, confidence = predict_language(text_input, model, vectorizer, feature_type)

        # Display result
        lang_info = language_info.get(prediction, {'display': prediction.capitalize(), 'color': '#666'})

        st.markdown(f"""
            <div class="result-card" style="background: linear-gradient(135deg, {lang_info['color']}20 0%, {lang_info['color']}40 100%); border: 2px solid {lang_info['color']};">
                <div style="font-size: 1.2rem; color: #666;">Detected Language</div>
                <div style="font-size: 2rem; font-weight: bold; color: {lang_info['color']};">{lang_info['display']}</div>
                <div style="font-size: 0.9rem; color: #888; margin-top: 10px;">Input: "{text_input[:100]}{'...' if len(text_input) > 100 else ''}"</div>
            </div>
        """, unsafe_allow_html=True)

        # Show confidence scores if available
        if confidence:
            st.markdown("### Confidence Scores")
            cols = st.columns(len(confidence))
            for idx, (lang, prob) in enumerate(sorted(confidence.items(), key=lambda x: x[1], reverse=True)):
                lang_display = language_info.get(lang, {'display': lang.capitalize()})['display']
                with cols[idx]:
                    st.metric(lang_display, f"{prob*100:.1f} percent")

elif predict_button and not text_input:
    st.warning("Please enter some text to analyze.")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #888; font-size: 0.8rem;'>"
    "CSC423 NLP Term Project | Language Identification System for Kenyan Languages"
    "</div>",
    unsafe_allow_html=True
)
