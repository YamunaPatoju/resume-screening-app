import streamlit as st
import pickle
import PyPDF2

# Load saved files
tfidf = pickle.load(open('tfidf.pkl', 'rb'))
model = pickle.load(open('clf.pkl', 'rb'))
encoder = pickle.load(open('encoder.pkl', 'rb'))

st.title("AI Resume Classifier (PDF Upload)")

# 📄 PDF extractor
def extract_text_from_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text

# 📤 Upload PDF instead of text input
uploaded_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])

if uploaded_file is not None:
    resume_text = extract_text_from_pdf(uploaded_file)

    st.subheader("Extracted Resume Text (Preview)")
    st.write(resume_text[:1500])  # preview only

    if st.button("Predict"):
        if resume_text.strip() == "":
            st.error("Could not extract text from PDF")
        else:
            vector = tfidf.transform([resume_text])
            prediction = model.predict(vector)
            category = encoder.inverse_transform(prediction)[0]

            st.success(f"Predicted Category: {category}")