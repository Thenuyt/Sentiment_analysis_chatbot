# backend/app.py
from flask import Flask, request, jsonify
from flask_cors import CORS
from model import predict_sentiment
from responses import responses
import random

app = Flask(__name__)
CORS(app)  # allow frontend to access backend

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    user_input = data.get("message")

    # Predict sentiment
    sentiment = predict_sentiment(user_input)

    # Pick a response
    reply = random.choice(responses[sentiment])

    return jsonify({"sentiment": sentiment, "reply": reply})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
