from flask import Flask, request, jsonify
import joblib
from textblob import TextBlob   # 👈 ADD THIS

app = Flask(__name__)

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    complaint = data["complaint"]

    # NLP classification
    vec = vectorizer.transform([complaint])
    prediction = model.predict(vec)[0]

    # 🧠 SENTIMENT ANALYSIS (ADD HERE)
    sentiment_score = TextBlob(complaint).sentiment.polarity

    if sentiment_score < -0.5:
        priority = "High"
    elif sentiment_score < 0:
        priority = "Medium"
    else:
        priority = "Low"

    return jsonify({
        "complaint": complaint, 
        "category": prediction,
        "sentiment": sentiment_score,
        "priority": priority
    })

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)