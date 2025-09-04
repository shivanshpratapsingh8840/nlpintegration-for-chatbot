import nltk
from nltk.stem import WordNetLemmatizer
import pickle
import json
import random

lemmatizer = WordNetLemmatizer()

# Load trained model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Load intents
with open("intents.json") as f:
    intents_data = json.load(f)

def preprocess(text):
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(token.lower()) for token in tokens]
    return " ".join(tokens)

def predict_intent(text):
    text = preprocess(text)
    features = vectorizer.transform([text]).toarray()
    predicted_intent = model.predict(features)[0]
    return predicted_intent

def get_response(intent):
    for i in intents_data["intents"]:
        if i["tag"] == intent:
            return random.choice(i["responses"])
    return "Sorry, I didn't quite get that."
