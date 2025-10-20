from flask import Flask, render_template, request
from gensim.models import Word2Vec
import joblib
import numpy as np
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import nltk

# Télécharger les ressources nécessaires de NLTK
nltk.download('punkt')
nltk.download('stopwords')

# Initialiser l'application Flask
app = Flask(__name__)

# Charger les modèles nécessaires
word2vec_model = Word2Vec.load("word2vec_model.bin")
xgb_model = joblib.load("model.pkl")

# Fonction de prétraitement du texte
def preprocess_text(text):
    # Nettoyage du texte
    text = re.sub(r'<.*?>', '', text)  # Enlever les balises HTML
    text = re.sub(r'http[s]?://\S+', '', text)  # Enlever les URLs
    text = re.sub(r'\d+', '', text)  # Enlever les chiffres
    text = re.sub(r'[^\w\s]', '', text)  # Enlever la ponctuation
    text = text.lower()  # Mettre en minuscule

    # Tokenisation
    words = word_tokenize(text)

    # Supprimer les mots vides (stop words)
    stop_words = set(stopwords.words('english'))
    filtered_words = [word for word in words if word not in stop_words]

    return filtered_words  # Retourne une liste de mots

# Fonction pour convertir le texte en vecteur Word2Vec
def doc_to_vector(text, model):
    word_vectors = [model.wv[word] for word in text if word in model.wv]
    return np.mean(word_vectors, axis=0) if word_vectors else np.zeros(model.vector_size)

# Route principale pour afficher la page HTML
@app.route("/")
def home():
    return render_template("index.html")

# Route pour gérer les prédictions
@app.route("/predict", methods=["POST"])
def predict():
    if "input_text" not in request.form:
        return "Error: No text provided!", 400

    input_text = request.form["input_text"]

    # Traitement du texte
    processed_text = preprocess_text(input_text)
    print("Texte brut :", input_text)
    print("Texte prétraité :", processed_text)

    # Génération du vecteur Word2Vec
    processed_vector = doc_to_vector(processed_text, word2vec_model)
    print("Mots reconnus par Word2Vec :", [word for word in 
        processed_text if word in word2vec_model.wv])
    print("Vecteur généré :", processed_vector)

    # Prédiction
    prediction = xgb_model.predict([processed_vector])
    print("Prédiction brute :", prediction)

    result = "Real News" if prediction[0] == 1 else "Fake News"
    print("Résultat final :", result)

    return render_template("index.html", prediction=result)


# Exécuter l'application Flask
if __name__ == "__main__":
    app.run(debug=True)
