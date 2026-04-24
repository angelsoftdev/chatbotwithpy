import random
import json
import pickle
import numpy as np
import nltk
from nltk.stem import WordNetLemmatizer
from keras.models import load_model

lemmatizer = WordNetLemmatizer()

# Cargar archivos
intents = json.load(open('intents.json', encoding='utf-8'))
words = pickle.load(open('words.pkl', 'rb'))
classes = pickle.load(open('classes.pkl', 'rb'))
model = load_model('chatbot_model.keras')

# Descargar recursos
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')

# Limpiar texto
def clean_up_sentence(sentence):
    sentence_words = nltk.word_tokenize(sentence.lower())
    sentence_words = [lemmatizer.lemmatize(word) for word in sentence_words]
    return sentence_words

# Bag of words
def bag_of_words(sentence):
    sentence_words = clean_up_sentence(sentence)
    bag = [0] * len(words)

    for w in sentence_words:
        for i, word in enumerate(words):
            if word == w:
                bag[i] = 1

    return np.array(bag)

# Predecir intención
def predict_class(sentence):
    bow = bag_of_words(sentence)
    res = model.predict(np.array([bow]), verbose=0)[0]

    ERROR_THRESHOLD = 0.25
    results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]

    results.sort(key=lambda x: x[1], reverse=True)

    return_list = []
    for r in results:
        return_list.append({
            "intent": classes[r[0]],
            "probability": str(r[1])
        })

    return return_list

# Obtener respuesta
def get_response(intents_list, intents_json):
    if len(intents_list) == 0:
        return "No entiendo, intenta decirlo de otra forma."

    tag = intents_list[0]['intent']

    for i in intents_json['intents']:
        if i['tag'] == tag:
            return random.choice(i['responses'])

    return "No tengo respuesta para eso."

# Loop del chat
print("🤖 Chatbot listo. Escribe 'salir' para terminar.\n")

while True:
    message = input("Tú: ")

    if message.lower() == "salir":
        print("Bot: Hasta luego 👋")
        break

    ints = predict_class(message)
    res = get_response(ints, intents)

    print("Bot:", res)