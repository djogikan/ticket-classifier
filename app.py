from pathlib import Path
from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

app = Flask(__name__)
threshold = 0.57


train = pd.read_csv(Path(__file__).with_name("train.csv"), keep_default_na=False)
model = make_pipeline(
    TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 6)),
    LogisticRegression(class_weight="balanced"),
)
model.fit(train["text"], train["service"])


@app.route("/", methods=["GET", "POST"])
def index():
    text = ""
    service = None
    score = None
    error = ""
    if request.method == "POST":
        text = request.form.get("text", "").strip()
        if not text or len(text) > 2000:
            error = "Введите текст заявки до 2000 символов."
            text = text[:2000]
        else:
            probabilities = model.predict_proba([text])
            score = float(probabilities.max())
            known_word = model[0].transform([text]).count_nonzero() > 0
            if known_word and score >= threshold:
                service = model.predict([text])[0]
    return render_template("index.html", text=text, service=service, score=score, error=error)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
