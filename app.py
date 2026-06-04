import streamlit as st
import pickle
import io
import numpy as np
import os
import sys

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Genre Predictor",
    page_icon="🎵",
    layout="centered",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=Plus+Jakarta+Sans:wght@300;400;500;600&display=swap');

/* ── Reset & base ── */
html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
    background-color: #0d0e12;
    color: #e2e8f0;
}

.stApp {
    background: radial-gradient(circle at 80% 0%, #0d2b26 0%, #0d0e12 60%),
                radial-gradient(circle at 10% 90%, #17112a 0%, transparent 50%);
    min-height: 100vh;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 3rem; padding-bottom: 3rem; max-width: 680px; }

/* ── Header ── */
.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: clamp(2.4rem, 6vw, 3.4rem);
    letter-spacing: -0.04em;
    line-height: 1.05;
    background: linear-gradient(135deg, #ffffff 20%, #00ff87 70%, #60efff 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.35rem;
}

.hero-sub {
    font-size: 0.8rem;
    font-weight: 600;
    color: #4a5568;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-bottom: 2.5rem;
}

/* ── Slider section label ── */
.section-label {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.75rem;
    font-weight: 500;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #00ff87;
    margin-bottom: 1.5rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid #1a1f2c;
}

/* ── Slider labels ── */
.slider-label {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: -0.6rem;
}
.slider-name {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.9rem;
    font-weight: 500;
    color: #f1f5f9;
    letter-spacing: 0.02em;
}
.slider-desc {
    font-size: 0.72rem;
    color: #4a5568;
}

/* ── Streamlit slider overrides ── */
div[data-testid="stSlider"] div[role="slider"] {
    background-color: #00ff87 !important;
    border: 2px solid #0d0e12 !important;
    box-shadow: 0 0 10px #00ff87aa !important;
}
div[data-testid="stSlider"] div[data-presentation="ui"] > div {
    background: #00ff87 !important;
}

/* ── Predict button ── */
.stButton > button {
    width: 100%;
    background: #11131a;
    color: #00ff87;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 0.9rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    border: 1px solid #00ff87;
    border-radius: 4px;
    padding: 0.9rem 2rem;
    cursor: pointer;
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
    margin-top: 0.5rem;
}
.stButton > button:hover {
    background: #00ff87;
    color: #0d0e12;
    box-shadow: 0 0 25px rgba(0, 255, 135, 0.4);
    transform: translateY(-1px);
}
.stButton > button:active {
    transform: translateY(0);
}

/* ── Error / warning box ── */
.warn-box {
    background: #1a1012;
    border: 1px solid #f87171;
    border-radius: 6px;
    padding: 1rem 1.2rem;
    color: #f87171;
    font-size: 0.88rem;
    margin-top: 1.5rem;
}

/* ── Divider ── */
.my-divider {
    border: none;
    border-top: 1px solid #1a1f2c;
    margin: 2rem 0 1.8rem;
}
</style>
""", unsafe_allow_html=True)


# ── Robust model loader ────────────────────────────────────────────────────────
class CompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if isinstance(module, bytes):
            module = module.decode("utf-8")
        if isinstance(name, bytes):
            name = name.decode("utf-8")
        module = module.replace("sklearn.neighbors.classification", "sklearn.neighbors._classification")
        module = module.replace("sklearn.neighbors.base", "sklearn.neighbors._base")
        module = module.replace("sklearn.utils.deprecation", "sklearn.utils._deprecation")
        return super().find_class(module, name)


@st.cache_resource
def load_model(path="genre_knn.pkl"):
    if not os.path.exists(path):
        return None, (
            f"Model file `{path}` not found. "
            "Place it in the same directory as this script."
        )

    raw = open(path, "rb").read()

    try:
        model = pickle.loads(raw)
        return model, None
    except Exception:
        pass

    try:
        model = CompatUnpickler(io.BytesIO(raw)).load()
        return model, None
    except Exception:
        pass

    try:
        import joblib
        model = joblib.load(path)
        return model, None
    except Exception:
        pass

    import sklearn
    diag = (
        f"**Could not load `{path}`** after trying alternate protocols.\n\n"
        f"**System Context:** Python {sys.version.split()[0]} / scikit-learn {sklearn.__version__}."
    )
    return None, diag

model, load_error = load_model()


# ── Genre emoji map ────────────────────────────────────────────────────────────
GENRE_EMOJI = {
    "pop": "🎤", "rock": "🎸", "jazz": "🎷", "classical": "🎻",
    "hip-hop": "🎧", "hiphop": "🎧", "hip hop": "🎧",
    "electronic": "🎛️", "edm": "🎛️", "dance": "💃",
    "country": "🤠", "r&b": "🎶", "rnb": "🎶",
    "metal": "🤘", "folk": "🪕", "blues": "🎺",
    "reggae": "🌴", "latin": "💃", "indie": "🎵",
}

def genre_emoji(g):
    return GENRE_EMOJI.get(g.lower().strip(), "🎵")

# Color ramp shifting from vibrant neon mint down to muted steel dark greens
BAR_COLORS = [
    "#00ff87", "#00e585", "#00cc80", "#00b278",
    "#009970", "#008066", "#056658", "#0b4d44",
]


# ── UI ─────────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">Genre Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">System Core · Live Engine Analysis</div>', unsafe_allow_html=True)

st.markdown('<div class="section-label">Input Parameters</div>', unsafe_allow_html=True)

# Sliders
col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="slider-label"><span class="slider-name">Tempo</span><span class="slider-desc">BPM</span></div>', unsafe_allow_html=True)
    tempo = st.slider("Tempo", 40, 220, 120, label_visibility="collapsed")

    st.markdown('<div class="slider-label"><span class="slider-name">Energy</span><span class="slider-desc">Velocity</span></div>', unsafe_allow_html=True)
    energy = st.slider("Energy", 0.0, 1.0, 0.5, 0.01, label_visibility="collapsed")

with col2:
    st.markdown('<div class="slider-label"><span class="slider-name">Danceability</span><span class="slider-desc">Rhythm Index</span></div>', unsafe_allow_html=True)
    danceability = st.slider("Danceability", 0.0, 1.0, 0.5, 0.01, label_visibility="collapsed")

    st.markdown('<div class="slider-label"><span class="slider-name">Acousticness</span><span class="slider-desc">Timbre Resonance</span></div>', unsafe_allow_html=True)
    acousticness = st.slider("Acousticness", 0.0, 1.0, 0.5, 0.01, label_visibility="collapsed")

st.markdown('<hr class="my-divider">', unsafe_allow_html=True)

predict_btn = st.button("Run System Inference")


# ── Prediction ─────────────────────────────────────────────────────────────────
if predict_btn:
    if load_error:
        st.markdown('<div class="warn-box">⚠️ <strong>Model load failed</strong></div>', unsafe_allow_html=True)
        st.markdown(load_error)
    else:
        import streamlit.components.v1 as components

        features = np.array([[tempo, energy, danceability, acousticness]])
        prediction = model.predict(features)[0]
        emoji = genre_emoji(str(prediction))

        has_proba = hasattr(model, "predict_proba")
        probabilities = model.predict_proba(features)[0] if has_proba else None
        classes = model.classes_ if has_proba else []

        if has_proba:
            max_prob = float(np.max(probabilities))
            conf_str = f"CONFIDENCE INDEX // {max_prob:.0%}"
        else:
            conf_str = "DETERMINISTIC CLASSIFICATION"

        bars_html = ""
        if has_proba:
            pairs = sorted(zip(classes, probabilities), key=lambda x: -x[1])
            for i, (g, p) in enumerate(pairs):
                color = BAR_COLORS[min(i, len(BAR_COLORS) - 1)]
                bars_html += f"""
                <div class="prob-row">
                  <div class="prob-genre-name">{g}</div>
                  <div class="prob-track">
                    <div class="prob-fill" style="width:{p*100:.1f}%;background:{color};box-shadow: 0 0 8px {color}66;"></div>
                  </div>
                  <div class="prob-pct">{p:.0%}</div>
                </div>"""

        card_height = 160 + (len(classes) if has_proba else 0) * 36
        components.html(f"""<!DOCTYPE html>
<html><head>
<meta charset="utf-8">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@700&family=Plus+Jakarta+Sans:wght@500;600&display=swap" rel="stylesheet">
<style>
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  body {{
    background: linear-gradient(135deg, #11131a 0%, #07080a 100%);
    border: 1px solid #1a1f2c;
    border-radius: 6px;
    padding: 2rem 2.2rem;
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: #e2e8f0;
  }}
  .result-genre {{
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 2.4rem;
    background: linear-gradient(135deg, #ffffff, #00ff87);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -0.03em;
    line-height: 1.1;
    margin-bottom: 0.25rem;
    text-transform: uppercase;
  }}
  .result-conf {{
    font-size: 0.7rem;
    color: #4a5568;
    letter-spacing: 0.12em;
    font-weight: 600;
    margin-bottom: 1.6rem;
  }}
  .prob-row {{
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 0.6rem;
  }}
  .prob-genre-name {{
    font-size: 0.78rem;
    font-weight: 600;
    color: #94a3b8;
    width: 100px;
    flex-shrink: 0;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }}
  .prob-track {{
    flex: 1;
    height: 4px;
    background: #1a1f2c;
    border-radius: 2px;
    overflow: hidden;
  }}
  .prob-fill {{
    height: 100%;
    border-radius: 2px;
  }}
  .prob-pct {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.78rem;
    color: #64748b;
    width: 38px;
    text-align: right;
    flex-shrink: 0;
  }}
</style>
</head>
<body>
  <div class="result-genre">{emoji} {prediction}</div>
  <div class="result-conf">{conf_str}</div>
  {bars_html}
</body></html>""", height=card_height, scrolling=False)