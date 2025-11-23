import pandas as pd
import nltk
import string
import pickle

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('wordnet')
nltk.download('stopwords')

# Clean text
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = "".join([c for c in text if c not in string.punctuation])
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)

# Load files
df = pd.read_csv("dataset.csv")

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Precompute cleaned patterns
df["clean_patterns"] = df["patterns"].apply(clean_text)

# Precompute vectors for entire dataset
pattern_vectors = vectorizer.transform(df["clean_patterns"])

def get_response(user_text, threshold=0.12):
    cleaned = clean_text(user_text)
    user_vec = vectorizer.transform([cleaned])

    sims = cosine_similarity(user_vec, pattern_vectors)[0]
    idx = sims.argmax()
    best_sim = sims[idx]

    if best_sim < threshold:
        return "I'm not fully sure about that. Could you please rephrase your question?"

    return df.loc[idx, "responses"]

# Run
if __name__ == "__main__":
    print("Panimalar Chatbot Ready 🙌")

    while True:
        q = input("You: ")
        if q.lower() in ["exit","quit","bye"]:
            print("Bot: Thank you! Have a great day 😊")
            break
        print("Bot:", get_response(q))
