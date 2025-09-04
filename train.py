import json
import nltk
import numpy as np
import pickle
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

nltk.download('punkt')
nltk.download('wordnet')

lemmatizer = WordNetLemmatizer()

with open('intents.json') as file:
    data = json.load(file)

corpus = []
labels = []
classes = []

for intent in data['intents']:
    for pattern in intent['patterns']:
        tokens = nltk.word_tokenize(pattern)
        tokens = [lemmatizer.lemmatize(w.lower()) for w in tokens]
        corpus.append(" ".join(tokens))
        labels.append(intent['tag'])
        if intent['tag'] not in classes:
            classes.append(intent['tag'])

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(corpus).toarray()
y = np.array(labels)

model = MultinomialNB()
model.fit(X, y)

with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)
with open('classes.pkl', 'wb') as f:
    pickle.dump(classes, f)

print("Model training complete and files saved.")
