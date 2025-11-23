import pandas as pd
import nltk
import string
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Download only required NLTK resources (no punkt)
nltk.download('wordnet')
nltk.download('stopwords')

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# -----------------------------------------
# Load Dataset
# -----------------------------------------
df = pd.read_csv("dataset.csv")

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# -----------------------------------------
# Text Cleaning Function (No word_tokenize)
# -----------------------------------------
def clean_text(text):
    text = text.lower()
    text = "".join([c for c in text if c not in string.punctuation])
    tokens = text.split()  # Faster, no punkt required
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

# Apply cleaning
df['clean_patterns'] = df['patterns'].apply(clean_text)

# -----------------------------------------
# Features and Labels
# -----------------------------------------
X = df['clean_patterns']
y = df['intent']

# -----------------------------------------
# Vectorization
# -----------------------------------------
vectorizer = TfidfVectorizer()
X_vectors = vectorizer.fit_transform(X)

# -----------------------------------------
# Train-Test Split
# -----------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_vectors, y, test_size=0.2, random_state=42
)

# -----------------------------------------
# Train Model
# -----------------------------------------
model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)

# -----------------------------------------
# Accuracy
# -----------------------------------------
accuracy = model.score(X_test, y_test)
print("Model Accuracy:", accuracy)

# -----------------------------------------
# Save Model + Vectorizer
# -----------------------------------------
with open("chatbot_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Training completed & model saved!")
