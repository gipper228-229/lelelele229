from flask import Flask, render_template, request
from mpmath.libmp import sage
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import re

app = Flask(__name__)

sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="blanchefort/rubert-base-cased-sentiment"
)


tokenizer = AutoTokenizer.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
model = AutoModelForCausalLM.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")

def extract_film_title(generated_text: str) -> str:

    if not generated_text:
        return ""

    m = re.search(r'«([^»]{2,100})»', generated_text)
    if m:
        return m.group(1).strip()

    return generated_text.strip().splitlines()[0][:80].strip()

def generate_recommendation(mood):
    prompt = (f"Посоветуй только один популярный фильм для человека, у которого {mood} настроение."
            f"Напиши только название фильма, без его описания и комментариев.")
    inputs =tokenizer (prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_length=70,
        do_sample=True,
        top_p=0.7,
        temperature=0.5,
        num_return_sequences=1
    )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text[len(prompt):].strip()


@app.route('/',methods=["GET","POST"])
def index():
    recommendation = ""
    user_text = ""

    if request.method == "POST":
        user_text = request.form["message"]

        result = sentiment_analyzer(user_text)[0]
        label = result["label"]

        if label == "POSITIVE":
            mood = "У тебя плохое настроение!"
        elif label == "NEUTRAL":
            mood = "Ну ты и нейтрал конечно.."
        elif label == "NEGATIVE":
            mood = "Поздравляю! Ваш диагноз: депрессия"
        else:
            mood = "Тут я бессилен"

        ai_text = extract_film_title(generate_recommendation(mood))
        recommendation = f"Настроение: {mood}.<br>Рекомендация: {ai_text}"

    return render_template("index.html", recommendation=recommendation, user_text=user_text)

'''
@app.route("/", methods=["GET", "POST"])
def submit():
    user_message = request.form.get("message", "")

    if not user_message.strip():
        reply = "Введи что нибудь"
    else:
        reply = f"Я получил инфу: {user_message}."

    return render_template("index.html", recommendation=recommendation, user_text=user_text)
'''

if __name__ == "__main__":
    app.run(debug=True)