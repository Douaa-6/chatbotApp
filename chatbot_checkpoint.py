
import nltk
import string
import random
import streamlit as st

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')
nltk.download('stopwords')

with open("ai.txt", "r", encoding="utf-8") as file:
    raw_text = file.read()

sentences = sent_tokenize(raw_text)

stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [
        word for word in tokens
        if word not in stop_words and word not in string.punctuation
    ]
    return " ".join(tokens)

processed_sentences = [preprocess(sentence) for sentence in sentences]

greetings = ["hello", "hi", "hey", "good morning", "good evening"]

greeting_responses = [
    "Hello! 👋 Ask me anything about Artificial Intelligence.",
    "Hi there! 😊 What would you like to know about AI?",
    "Hey! 🤖 I'm ready to answer your AI questions!"
]

def get_most_relevant_sentence(user_query):
    processed_query = preprocess(user_query)

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(
        processed_sentences + [processed_query]
    )

    similarity_scores = cosine_similarity(
        tfidf_matrix[-1], tfidf_matrix[:-1]
    )

    max_score = similarity_scores.max()
    index = similarity_scores.argmax()

    if max_score < 0.2:
        return "Sorry 😕 I couldn't find a good answer. Try asking in a different way."

    return sentences[index]

def chatbot(user_input):
    user_input = user_input.lower().strip()

    if user_input == "":
        return "Please type a question 🙂"

    # Greeting detection
    for word in greetings:
        if word in user_input:
            return random.choice(greeting_responses)

    return get_most_relevant_sentence(user_input)

# --------- Streamlit App ----------
def main():
    st.title("🤖 AI Chatbot")
    st.write("Ask me anything about Artificial Intelligence!")

    user_input = st.text_input("Your question:")

    if st.button("Ask"):
        response = chatbot(user_input)
        st.success(response)

if __name__ == "__main__":
    main()
