import streamlit as st
import pickle

# Load saved files
tfidf = pickle.load(open('tfidf.pkl', 'rb'))
model = pickle.load(open('clf.pkl', 'rb'))
encoder = pickle.load(open('encoder.pkl', 'rb'))

st.title("AI Resume Classifier")

resume_text = st.text_area("Paste Resume Here")

if st.button("Predict"):
    vector = tfidf.transform([resume_text])
    prediction = model.predict(vector)
    category = encoder.inverse_transform(prediction)[0]

    st.success(f"Predicted Category: {category}")