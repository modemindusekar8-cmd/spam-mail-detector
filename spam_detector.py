import pandas as pd
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

data = pd.read_csv("spam.csv", encoding="latin-1")
data = data.iloc[:, :2]
data.columns = ["label", "message"]
data["label"] = data["label"].map({"ham":0,"spam":1})

def clean_text(text):
    text = text.lower()
    text = re.sub(r"\d+","",text)
    text = text.translate(str.maketrans("","",string.punctuation))
    return " ".join(text.split())

data["message"] = data["message"].apply(clean_text)

X_train,X_test,y_train,y_test=train_test_split(
    data["message"],data["label"],test_size=0.2,random_state=42)

vectorizer=TfidfVectorizer(stop_words="english")
X_train=vectorizer.fit_transform(X_train)
X_test=vectorizer.transform(X_test)

model=MultinomialNB()
model.fit(X_train,y_train)

pred=model.predict(X_test)
print("Accuracy:",accuracy_score(y_test,pred))
print(classification_report(y_test,pred))
print(confusion_matrix(y_test,pred))

def predict_email(msg):
    vec=vectorizer.transform([clean_text(msg)])
    return "Spam" if model.predict(vec)[0]==1 else "Not Spam"

print(predict_email("Congratulations! You won a free iPhone."))
