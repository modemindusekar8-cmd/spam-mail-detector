import streamlit as st
import pandas as pd
import re
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Load dataset
data = pd.read_csv("spam.csv", encoding="latin-1")
data = data.iloc[:, :2]
data.columns = ["label", "message"]

# Convert labels
data["label"] = data["label"].map({"ham": 0, "spam": 1})

# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())

data["message"] = data["message"].apply(clean_text)

# Train model
X = data["message"]
y = data["label"]

vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(X)

model = MultinomialNB()
model.fit(X, y)

# Prediction function
def predict(message):
    message = clean_text(message)
    vector = vectorizer.transform([message])
    prediction = model.predict(vector)

    if prediction[0] == 1:
        return "🚨 Spam"
    else:
        return "✅ Not Spam"

# Streamlit UI
st.title("📧 Spam Mail Detector")

st.write("Enter a message below to check if it is Spam or Not Spam.")

user_input = st.text_area("Message")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter a message.")
    else:
        result = predict(user_input)
        st.success(result)