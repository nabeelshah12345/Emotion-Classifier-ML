
import streamlit as st
import joblib
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# ------------------------------
# NLTK resources (safe download)
# ------------------------------
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

# ------------------------------
# Load model, vectorizer, label mapping
# ------------------------------
model = joblib.load('BOW_LogisticRegression.pkl')
bow = joblib.load('bow_vectorizer.pkl')
emotions_dic = joblib.load('label_mapping.pkl')

# number -> emotion name (reverse of training-time mapping)
reverse_mapping = {v: k for k, v in emotions_dic.items()}

# ------------------------------
# Same cleaning steps used during training
# ------------------------------
def remove_punctuation(text):
    return text.translate(str.maketrans('', '', string.punctuation))

def remove_numbers(text):
    return "".join([i for i in text if not i.isdigit()])

def remove_url(text):
    return "".join([i for i in text if not i.startswith("http")])

def remove_tags(text):
    return "".join([i for i in text if not i.startswith("<")])

def remove_emojis(text):
    return "".join([i for i in text if i.isascii()])

def remove_stopwords(text):
    words = word_tokenize(text)
    cleaned = [w for w in words if w not in stop_words]
    return " ".join(cleaned)

def clean_text(text):
    text = text.lower()
    text = remove_punctuation(text)
    text = remove_numbers(text)
    text = remove_url(text)
    text = remove_tags(text)
    text = remove_emojis(text)
    text = remove_stopwords(text)
    return text

# ------------------------------
# Emoji mapping for nicer display
# ------------------------------
emotion_emojis = {
    'joy': '😄',
    'sadness': '😢',
    'anger': '😡',
    'fear': '😨',
    'love': '❤️',
    'surprise': '😲'
}

# ------------------------------
# Streamlit UI
# ------------------------------
st.set_page_config(page_title="Emotion Classifier", page_icon="🎭")


st.markdown(
    "<p style='color: #FFFAFA; font-weight: bold; text-align: center; font-size: 40px;'>🎭 Text Emotion Classifier</p>",
    unsafe_allow_html=True
)
st.caption("Made by Nabeel Shahid")


user_input = st.text_area("Enter your text here:", height=120)

if st.button("Predict Emotion"):
    if user_input.strip() == "":
        st.warning("Please enter some text first.")
    else:
        cleaned = clean_text(user_input)
        vectorized = bow.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        emotion_name = reverse_mapping[prediction]

        emoji = emotion_emojis.get(emotion_name, "")
        st.success(f"Predicted Emotion: **{emotion_name.upper()}** {emoji}")

        # Optional: show prediction probabilities
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(vectorized)[0]
            st.subheader("Confidence per emotion:")
            prob_dict = {reverse_mapping[i]: probs[i] for i in range(len(probs))}
            sorted_probs = dict(sorted(prob_dict.items(), key=lambda x: x[1], reverse=True))
            st.bar_chart(sorted_probs)
            
            
# cd "D:\coding\Python\ALL ML Projects\Emotion_Classifier"
# python -m streamlit run emotion.py