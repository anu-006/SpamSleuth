import streamlit as st
import pandas as pd
import pickle
import string
import nltk
from pathlib import Path
from datetime import datetime
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Initialize session state
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

def load_css():
    with open("style.css", "r", encoding="utf-8") as file:
        st.markdown(
            f"<style>{file.read()}</style>",
            unsafe_allow_html=True
        )

load_css()

# Load TF-IDF vectorizer
with open("models/tf_idf.pkl", "rb") as file:
    tf_idf = pickle.load(file)

with open("models/model.pkl", "rb") as file:
    model = pickle.load(file)

st.title('SpamSleuth')
st.text('Detect unwanted messages. Understand the predictions.')

tab1,tab2,tab3=st.tabs([
    "🔍 Spam Detector",
    "📊 Model Performance",
    "ℹ️ About"
])

#take input
text = st.text_area(
    "Enter your SMS message",
    placeholder="Paste your SMS message here to check whether it is spam or legitimate...",
    height=150,
    max_chars=5000,
    key="sms_input"
)

st.caption(f"Characters: {len(text)} / 5000")

if st.button('Predict'):
   if not text.strip():
        st.warning("Please enter a message first.")

   else:
    #preprocess the input
    ps=PorterStemmer()
    stop_word=set(stopwords.words('english'))

    def text_preprocessing(text):
        text = text.lower()
        text = word_tokenize(text)


        y = []
        for word in text :
            if word.isalnum():
                y.append(word)

        text = y[:]
        y.clear()

        for word in text:
            if word not in stop_word and word not in string.punctuation:
                y.append(word)
        text = y[:]
        y.clear()

        for word in text:
            y.append(ps.stem(word))

        return " ".join(y)
    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history=[]

    transformed_text=text_preprocessing(text)

    # vectorize (here tf-idf)
    vectorized=tf_idf.transform([transformed_text])

    #predict
    prediction=model.predict(vectorized)[0]

    probability=model.predict_proba(vectorized)[0]
    spam=list(model.classes_).index(1)
    spam_probability=probability[spam]*100
    ham_probability=100-spam_probability
    
    st.session_state.prediction_history.append({
    "Message": text,
    "Prediction": "Spam" if prediction == 1 else "Ham",
    "Spam Probability": f"{spam_probability:.2f}%",
    "Ham Probability": f"{ham_probability:.2f}%",
    "Timestamp": datetime.now().strftime("%d-%m-%Y %H:%M:%S")
})


    st.divider()

    st.subheader("Analysis Result")

    if prediction == 1:
        st.error("🚨 Spam Message Detected")
    else:
        st.success("✅ Legitimate Message")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Spam Probability",
            f"{spam_probability:.4f}%"
        )

    with col2:
        st.metric(
            "Ham Probability",
            f"{ham_probability:.4f}%"
        )
                
            
with tab1:
    st.subheader("Recent Prediction History")

    if st.session_state.prediction_history:

        history_df = pd.DataFrame(
            st.session_state.prediction_history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No messages analysed yet.")

    if st.button("Clear History"):
        st.session_state.prediction_history = []
        st.rerun()

with tab2:

    st.header("Model Performance")

    model_results = pd.DataFrame({

        "Model": [
            "Random Forest",
            "Multinomial NB",
            "Bernoulli NB",
            "Gaussian NB",
            "Logistic Regression"
        ],

        "Accuracy": [97.58, 97.00, 97.97, 84.53, 96.23],

        "Precision": [99.07, 98.08, 99.11, 44.03, 100.00],

        "Recall": [81.68, 77.86, 84.73, 81.68, 70.23],

        "F1 Score": [89.54, 86.81, 91.36, 57.22, 82.51]

    })

    st.subheader("Classifier Comparison")

    st.dataframe(
        model_results,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("F1 Score Comparison")

    chart_data = model_results.set_index("Model")[["F1 Score"]]

    st.bar_chart(chart_data)

    st.info(
        "Bernoulli Naive Bayes is the currently selected model."
    )


with tab3:

    st.header("About SpamSleuth")

    st.write("""
    SpamSleuth is an SMS spam classification application
    developed using Natural Language Processing and
    Machine Learning.

    It classifies incoming SMS messages into two categories:
    Spam and Ham.
    """)

    st.subheader("Technology Stack")

    st.markdown("""
    - Python
    - Streamlit
    - NLTK
    - TF-IDF Vectorization
    - Bernoulli Naive Bayes
    - Pandas
    - Scikit-learn
    """)

    st.subheader("Machine Learning Workflow")

    st.write("""
    1. Text preprocessing
    2. Tokenization
    3. Stopword removal
    4. Stemming
    5. TF-IDF vectorization
    6. Bernoulli Naive Bayes classification
    """)

    st.subheader("Limitations")

    st.write("""
    Model probabilities are estimates and may not represent
    perfectly calibrated confidence. Unseen messages may
    sometimes be misclassified.
    """)
        