from flask import Flask, render_template, request, jsonify
import pandas as pd
import nltk
import string
import pickle

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.metrics.pairwise import cosine_similarity

# Initialize Flask
app = Flask(__name__)

# Download NLTK data
nltk.download('stopwords')
nltk.download('wordnet')

# -------- TEXT CLEANING --------
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = "".join([c for c in text if c not in string.punctuation])
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)

# -------- LOAD DATA --------
df = pd.read_csv("dataset.csv")

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Clean all patterns once
df["clean_patterns"] = df["patterns"].apply(clean_text)

# Create vectors for ALL patterns (Global Retrieval)
pattern_vectors = vectorizer.transform(df["clean_patterns"])

# -------- GLOBAL RETRIEVAL RESPONSE SYSTEM --------
def get_best_response(user_text, threshold=0.12):
    cleaned = clean_text(user_text)
    user_vec = vectorizer.transform([cleaned])

    # Compare with ALL dataset rows
    sims = cosine_similarity(user_vec, pattern_vectors)[0]
    idx = sims.argmax()
    best_sim = sims[idx]

    if best_sim < threshold:
        return "I'm not fully sure about that. Could you please rephrase your question?"

    return df.loc[idx, "responses"]

# -------- ROUTES --------
@app.route("/")
def home():
    return render_template("index.html")   # floating widget page

@app.route("/widget")
def widget():
    return render_template("widget.html")

@app.route("/get_response", methods=["POST"])
def get_response():
    user_msg = request.json.get("message", "")
    reply = get_best_response(user_msg)
    return jsonify({"reply": reply})

# -------- RUN SERVER --------
if __name__ == "__main__":
    app.run(debug=True)
