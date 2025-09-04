import json
import nltk
import pickle
import random
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()
nltk.download('punkt')

model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
classes = pickle.load(open('classes.pkl', 'rb'))

with open('intents.json') as file:
    data = json.load(file)

def preprocess_text(text):
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(w.lower()) for w in tokens]
    return " ".join(tokens)

def predict_intent(text):
    processed = preprocess_text(text)
    X = vectorizer.transform([processed]).toarray()
    prediction = model.predict(X)[0]
    return prediction

def get_response(intent):
    for intent_data in data['intents']:
        if intent_data['tag'] == intent:
            return random.choice(intent_data['responses'])
    return "Sorry, I didn't understand that."
