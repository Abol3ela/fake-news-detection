import re
import threading
import webbrowser
import joblib
import nltk
import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Ensure NLTK data exists locally without forcing internet calls
for pkg, path in [
    ("stopwords", "corpora/stopwords"),
    ("wordnet", "corpora/wordnet"),
    ("omw-1.4", "corpora/omw-1.4"),
]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(pkg, quiet=True)

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# Load tuned model (C=0.5, Accuracy: 96.14%) and TF-IDF vectorizer
best_model = joblib.load("svm_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")
feature_names = tfidf.get_feature_names_out()
coefs = best_model.coef_[0]
intercept = float(best_model.intercept_[0])


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)  # Remove URLs
    text = re.sub(r"\breuters\b", "", text)     # Remove Reuters mentions
    text = re.sub(r"[^a-z\s]", " ", text)       # Keep letters only
    words = [
        lemmatizer.lemmatize(w)
        for w in text.split()
        if w not in stop_words and len(w) > 2
    ]
    return " ".join(words)


app = FastAPI(title="Fake News Detection System")


class ArticleRequest(BaseModel):
    text: str


@app.post("/predict")
def predict(req: ArticleRequest):
    raw_text = req.text.strip()
    if not raw_text:
        return {"error": "Please enter a news headline or article first."}

    cleaned = clean_text(raw_text)
    vec = tfidf.transform([cleaned])

    decision = float(best_model.decision_function(vec)[0])
    fake_prob = float(1.0 / (1.0 + np.exp(-decision)))
    real_prob = 1.0 - fake_prob
    label = "Fake News" if fake_prob >= 0.5 else "Real News"

    # Extract top contributing words/bigrams in this article
    indices = vec.nonzero()[1]
    contributions = [(str(feature_names[i]), float(vec[0, i] * coefs[i])) for i in indices]
    contributions.sort(key=lambda x: x[1])

    real_words = [{"word": w, "score": round(s, 4)} for w, s in contributions if s < 0][:5]
    fake_words = [{"word": w, "score": round(s, 4)} for w, s in contributions[::-1] if s > 0][:5]

    return {
        "label": label,
        "real_pct": round(real_prob * 100, 2),
        "fake_pct": round(fake_prob * 100, 2),
        "decision_score": round(decision, 4),
        "word_count": len(raw_text.split()),
        "matched_features": len(indices),
        "real_words": real_words,
        "fake_words": fake_words,
    }


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Fake News Detection System — Group 24</title>
<style>
  :root {
    --bg: #f1f5f9;
    --surface: #ffffff;
    --navy: #0f172a;
    --navy-soft: #1e293b;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #64748b;
    --real: #059669;
    --real-bg: #ecfdf5;
    --real-border: #a7f3d0;
    --fake: #dc2626;
    --fake-bg: #fef2f2;
    --fake-border: #fecaca;
    --accent: #0f172a;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  header {
    background: linear-gradient(135deg, var(--navy) 0%, var(--navy-soft) 100%);
    color: #fff;
    padding: 20px 32px;
    border-bottom: 3px solid var(--accent);
  }
  .header-inner {
    max-width: 1200px;
    margin: 0 auto;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
  }
  .brand h1 { font-size: 1.45rem; font-weight: 700; letter-spacing: -0.01em; }
  .brand p { font-size: 0.85rem; color: #cbd5e1; margin-top: 2px; }
  .metrics-bar { display: flex; flex-wrap: wrap; gap: 10px; }
  .metric-pill {
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.15);
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 0.78rem;
  }
  .metric-pill span { color: #94a3b8; display: block; font-size: 0.68rem; text-transform: uppercase; }
  .metric-pill strong { color: #f8fafc; font-size: 0.92rem; }

  main {
    max-width: 1200px;
    margin: 26px auto;
    padding: 0 20px;
    display: grid;
    grid-template-columns: 1.15fr 0.85fr;
    gap: 22px;
  }
  @media (max-width: 900px) { main { grid-template-columns: 1fr; } }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 22px;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
  }
  .card-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: var(--navy);
    margin-bottom: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .word-badge { font-size: 0.78rem; font-weight: 500; color: var(--muted); }

  textarea {
    width: 100%;
    min-height: 230px;
    border: 1.5px solid var(--border);
    border-radius: 10px;
    padding: 14px;
    font-family: inherit;
    font-size: 0.95rem;
    resize: vertical;
    transition: border-color 0.2s;
    background: #f8fafc;
  }
  textarea:focus {
    outline: none;
    border-color: var(--accent);
    background: #fff;
  }

  .presets {
    margin-top: 12px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .presets-label { font-size: 0.78rem; color: var(--muted); font-weight: 600; }
  .chip {
    background: #f1f5f9;
    border: 1px solid #cbd5e1;
    color: #334155;
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 0.78rem;
    cursor: pointer;
    transition: all 0.15s;
  }
  .chip:hover { background: #e2e8f0; border-color: #94a3b8; }

  .actions {
    margin-top: 16px;
    display: flex;
    gap: 10px;
  }
  .btn-primary {
    flex: 1;
    background: var(--accent);
    color: #fff;
    border: none;
    border-radius: 10px;
    padding: 12px 18px;
    font-size: 0.95rem;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s;
  }
  .btn-primary:hover { background: #334155; }
  .btn-secondary {
    background: #fff;
    color: #475569;
    border: 1px solid #cbd5e1;
    border-radius: 10px;
    padding: 12px 18px;
    font-size: 0.9rem;
    font-weight: 600;
    cursor: pointer;
  }
  .btn-secondary:hover { background: #f8fafc; }

  /* Results Panel */
  .empty-state {
    text-align: center;
    padding: 60px 20px;
    color: var(--muted);
  }
  .empty-icon { font-size: 2.4rem; margin-bottom: 8px; }
  .verdict-box {
    border-radius: 12px;
    padding: 18px;
    text-align: center;
    margin-bottom: 18px;
    border: 1.5px solid var(--border);
  }
  .verdict-real { background: var(--real-bg); border-color: var(--real-border); color: var(--real); }
  .verdict-fake { background: var(--fake-bg); border-color: var(--fake-border); color: var(--fake); }
  .verdict-tag { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 700; opacity: 0.85; }
  .verdict-label { font-size: 1.75rem; font-weight: 800; margin: 2px 0; }
  .verdict-sub { font-size: 0.82rem; color: #475569; }

  .bar-group { margin-bottom: 14px; }
  .bar-header { display: flex; justify-content: space-between; font-size: 0.85rem; font-weight: 600; margin-bottom: 5px; }
  .bar-track { height: 10px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 999px; transition: width 0.45s ease; }
  .fill-real { background: var(--real); }
  .fill-fake { background: var(--fake); }

  .explain-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-top: 18px;
    padding-top: 16px;
    border-top: 1px solid var(--border);
  }
  .explain-col h4 { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 8px; }
  .explain-col.real h4 { color: var(--real); }
  .explain-col.fake h4 { color: var(--fake); }
  .word-item {
    display: flex;
    justify-content: space-between;
    font-size: 0.8rem;
    padding: 4px 8px;
    border-radius: 6px;
    margin-bottom: 5px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .explain-col.real .word-item { background: var(--real-bg); color: #065f46; }
  .explain-col.fake .word-item { background: var(--fake-bg); color: #991b1b; }
  .none-msg { font-size: 0.78rem; color: var(--muted); font-style: italic; }
</style>
</head>
<body>

<header>
  <div class="header-inner">
    <div class="brand">
      <h1>Fake News Detection System</h1>
      <p>AI Mini Project 2 • Group 24 • Linear SVM + TF-IDF (20,000 Bigram Features)</p>
    </div>
    <div class="metrics-bar">
      <div class="metric-pill"><span>Test Accuracy</span><strong>96.14%</strong></div>
      <div class="metric-pill"><span>F1-Score</span><strong>95.61%</strong></div>
      <div class="metric-pill"><span>Precision</span><strong>96.35%</strong></div>
      <div class="metric-pill"><span>Best Hyperparam</span><strong>C = 0.5</strong></div>
    </div>
  </div>
</header>

<main>
  <section class="card">
    <div class="card-title">
      <span>News Article Input</span>
      <span class="word-badge" id="wordCount">0 words</span>
    </div>
    <textarea id="newsInput" placeholder="Paste any English news headline or full article here..."></textarea>

    <div class="presets">
      <span class="presets-label">Quick Samples:</span>
      <button class="chip" onclick="loadSample('real')">Official News (Real)</button>
      <button class="chip" onclick="loadSample('fake')">Clickbait (Fake)</button>
      <button class="chip" onclick="loadSample('kyiv')">Kyiv Report (Real)</button>
    </div>

    <div class="actions">
      <button class="btn-primary" onclick="analyze()">Analyze Article</button>
      <button class="btn-secondary" onclick="clearAll()">Clear</button>
    </div>
  </section>

  <section class="card">
    <div class="card-title">
      <span>Classification & Explainability</span>
      <span class="word-badge" id="featBadge">Offline Local Engine</span>
    </div>

    <div id="emptyState" class="empty-state">
      <div class="empty-icon">📰</div>
      <p>Paste an article or choose a quick sample on the left, then click <strong>Analyze Article</strong>.</p>
    </div>

    <div id="resultArea" style="display:none;">
      <div id="verdictBox" class="verdict-box">
        <div class="verdict-tag">Predicted Classification</div>
        <div id="verdictLabel" class="verdict-label">—</div>
        <div id="verdictSub" class="verdict-sub">—</div>
      </div>

      <div class="bar-group">
        <div class="bar-header"><span>Real News Confidence</span><span id="realPct">0%</span></div>
        <div class="bar-track"><div id="realBar" class="bar-fill fill-real" style="width:0%"></div></div>
      </div>

      <div class="bar-group">
        <div class="bar-header"><span>Fake News Confidence</span><span id="fakePct">0%</span></div>
        <div class="bar-track"><div id="fakeBar" class="bar-fill fill-fake" style="width:0%"></div></div>
      </div>

      <div class="explain-grid">
        <div class="explain-col real">
          <h4>Top Signals → Real</h4>
          <div id="realWords"></div>
        </div>
        <div class="explain-col fake">
          <h4>Top Signals → Fake</h4>
          <div id="fakeWords"></div>
        </div>
      </div>
    </div>
  </section>
</main>

<script>
const SAMPLES = {
  real: "The Federal Reserve announced on Wednesday that it will keep interest rates steady following its two-day policy meeting in Washington, citing balanced inflation risks and steady labor market growth.",
  fake: "SHOCKING! Secret aliens discovered living under the White House, mainstream media hiding the truth! Click link to watch leaked video before it gets deleted!",
  kyiv: "KYIV, Dec 11 - A car bomb in central Kyiv killed a general and three other people on Friday in a rare attack targeting top security personnel, which Ukraine said was a terrorist act by Russia aimed at destabilising the country. Hours later, Russian strikes on two passenger buses in southeastern Ukraine killed at least 25 people, officials said."
};

const inputEl = document.getElementById("newsInput");
inputEl.addEventListener("input", () => {
  const words = inputEl.value.trim() ? inputEl.value.trim().split(/\\s+/).length : 0;
  document.getElementById("wordCount").textContent = words + " words";
});

function loadSample(key) {
  inputEl.value = SAMPLES[key];
  inputEl.dispatchEvent(new Event("input"));
  analyze();
}

function clearAll() {
  inputEl.value = "";
  inputEl.dispatchEvent(new Event("input"));
  document.getElementById("emptyState").style.display = "block";
  document.getElementById("resultArea").style.display = "none";
  document.getElementById("featBadge").textContent = "Offline Local Engine";
}

async function analyze() {
  const text = inputEl.value.trim();
  if (!text) return;

  const res = await fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text })
  });
  const data = await res.json();
  if (data.error) return alert(data.error);

  document.getElementById("emptyState").style.display = "none";
  document.getElementById("resultArea").style.display = "block";
  document.getElementById("featBadge").textContent = data.matched_features + " TF-IDF features matched";

  const box = document.getElementById("verdictBox");
  const isFake = data.label === "Fake News";
  box.className = "verdict-box " + (isFake ? "verdict-fake" : "verdict-real");
  document.getElementById("verdictLabel").textContent = data.label.toUpperCase();
  document.getElementById("verdictSub").textContent =
    "SVM Decision Score f(x) = " + (data.decision_score >= 0 ? "+" : "") + data.decision_score;

  document.getElementById("realPct").textContent = data.real_pct + "%";
  document.getElementById("fakePct").textContent = data.fake_pct + "%";
  document.getElementById("realBar").style.width = data.real_pct + "%";
  document.getElementById("fakeBar").style.width = data.fake_pct + "%";

  const realList = document.getElementById("realWords");
  realList.innerHTML = data.real_words.length
    ? data.real_words.map(i => `<div class="word-item"><span>${i.word}</span><span>${i.score}</span></div>`).join("")
    : `<div class="none-msg">No strong Real signals</div>`;

  const fakeList = document.getElementById("fakeWords");
  fakeList.innerHTML = data.fake_words.length
    ? data.fake_words.map(i => `<div class="word-item"><span>${i.word}</span><span>+${i.score}</span></div>`).join("")
    : `<div class="none-msg">No strong Fake signals</div>`;
}
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home():
    return HTML_PAGE


if __name__ == "__main__":
    threading.Timer(1.0, lambda: webbrowser.open("http://127.0.0.1:8000")).start()
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")