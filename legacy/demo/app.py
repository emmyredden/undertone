"""Undertone demo: upload a photo (or use the webcam) and get your color season.

    pip install gradio
    python legacy/demo/app.py --checkpoint runs/exp1/best.pt
    python legacy/demo/app.py --share          # also prints a public link you can send people

Then open http://127.0.0.1:7860 in your browser.
"""
import argparse
import base64
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import gradio as gr
import pandas as pd

from undertone.config import SEASONS
from undertone.predict import predict_season
from undertone.skin import draw_regions

INK, MUTED, PAGE, LINE = "#1D1D1F", "#6E6E73", "#F5F5F7", "#E8E8ED"

METAL_COLORS = {
    "yellow gold": ("#F3D27A", "#B8892B"), "rose gold": ("#F2C3B3", "#B9796A"),
    "silver": ("#F1F2F4", "#9EA3AA"), "white gold": ("#F6F4EE", "#B7B2A3"),
    "platinum": ("#F2F2F0", "#A9A9A6"), "bronze": ("#E0A86A", "#8C5A2B"),
    "copper": ("#E9A27A", "#97502E"),
}

CSS = f"""
.gradio-container {{width: 100% !important; max-width: 1120px !important; margin: 0 auto !important;
  padding: 40px 28px 64px !important; background: {PAGE} !important;}}
footer {{display: none !important;}}
body, .gradio-container {{color: {INK}; -webkit-font-smoothing: antialiased;}}

/* header */
#ut-head {{margin-bottom: 28px;}}
#ut-head .mark {{font-weight: 700; font-size: 17px; letter-spacing: -0.01em; margin: 0 0 40px;}}
#ut-head .mark span {{display:inline-block; width:14px; height:14px; border-radius:50%; margin-right:8px;
  vertical-align:-1px; background: conic-gradient(#FF7F61 0 25%, #A7C7E7 0 50%, #B7410E 0 75%, #2240A8 0);}}
#ut-head h1 {{font-size: clamp(40px, 6vw, 64px); font-weight: 800; letter-spacing: -0.035em;
  line-height: 1.02; margin: 0 0 14px;}}
#ut-head p {{font-size: 19px; color: {MUTED}; max-width: 34em; margin: 0; line-height: 1.45;}}

.ut-flush, .ut-flush > div, .ut-flush .prose {{padding: 0 !important; margin: 0 !important;}}
#ut-examples > .label {{display: none !important;}}
.ut-ex {{color: {MUTED}; font-size: 14px; margin: 10px 0 0 !important;}}
.gradio-container main, .gradio-container .contain {{width: 100% !important;}}

/* panels */
#ut-left, #ut-right {{background: #fff; border-radius: 28px; padding: 22px !important; gap: 16px !important;}}
#ut-photo {{border-radius: 20px !important; overflow: hidden; border: 1.5px dashed #D2D2D7 !important;
  background: #FBFBFD !important;}}
#ut-photo .icon-button-wrapper, #ut-photo label[data-testid="block-label"] {{display:none !important;}}
.ut-tip {{color: {MUTED}; font-size: 14px; margin: 2px 0 0 !important; text-align: center;}}

/* the one chunky button */
#ut-go {{background: {INK} !important; color: #fff !important; border: none !important;
  border-radius: 999px !important; font-size: 17px !important; font-weight: 700 !important;
  padding: 16px 20px !important; box-shadow: 0 5px 0 #000 !important; transform: translateY(0);
  transition: transform .08s ease, box-shadow .08s ease;}}
#ut-go:hover {{background: #2C2C2E !important;}}
#ut-go:active {{transform: translateY(5px); box-shadow: 0 0 0 #000 !important;}}
#ut-go:focus-visible {{outline: 3px solid #0071E3; outline-offset: 4px;}}

/* examples as round faces */
#ut-examples {{background: transparent !important; border: none !important;}}
#ut-examples .label, #ut-examples [data-testid="block-label"] {{font-size: 14px !important;
  color: {MUTED} !important; font-weight: 500 !important; background: none !important; border: none !important;}}
#ut-examples img {{border-radius: 50% !important; width: 56px !important; height: 56px !important; object-fit: cover;}}
#ut-examples button {{border-radius: 50% !important; padding: 0 !important; border: 2px solid transparent !important;
  background: none !important;}}
#ut-examples button:hover {{border-color: {INK} !important;}}

/* result */
.ut-empty {{min-height: 460px; display:flex; flex-direction:column; align-items:center; justify-content:center;
  text-align:center; color: {MUTED}; font-size: 17px; gap: 22px;}}
.ut-empty .ring {{width: 168px; height: 168px; border-radius: 50%; border: 14px solid {LINE};}}
.ut-result {{display:flex; flex-direction:column; align-items:center; text-align:center; padding: 8px 4px 4px;}}
.ut-drape {{width: 196px; height: 196px; border-radius: 50%; padding: 15px; background: var(--ring);
  animation: ut-drape .9s cubic-bezier(.2,.8,.2,1) both;}}
.ut-drape img {{width: 100%; height: 100%; border-radius: 50%; object-fit: cover; border: 5px solid #fff; display:block;}}
@keyframes ut-drape {{from {{transform: rotate(-40deg) scale(.92); opacity: 0;}} to {{transform: none; opacity: 1;}}}}
@media (prefers-reduced-motion: reduce) {{.ut-drape {{animation: none;}}}}
.ut-you {{color: {MUTED}; font-size: 15px; margin: 22px 0 2px;}}
.ut-season {{font-size: 64px; font-weight: 800; letter-spacing: -0.04em; line-height: 1; margin: 0;}}
.ut-desc {{color: {MUTED}; font-size: 17px; margin: 10px 0 0; max-width: 26em; line-height: 1.4;}}
.ut-facts {{display:flex; gap: 8px; flex-wrap: wrap; justify-content:center; margin-top: 16px;}}
.ut-fact {{background: {PAGE}; border-radius: 999px; padding: 7px 14px; font-size: 14px; font-weight: 600;}}
.ut-section {{width: 100%; text-align: left; margin-top: 30px;}}
.ut-section h3 {{font-size: 15px; font-weight: 700; margin: 0 0 12px;}}
.ut-swatches {{display:grid; grid-template-columns: repeat(6, 1fr); gap: 10px;}}
.ut-sw i {{display:block; aspect-ratio: 1; border-radius: 16px; box-shadow: inset 0 0 0 1px rgba(0,0,0,.06);}}
.ut-sw span {{display:block; font-size: 12.5px; color: {MUTED}; margin-top: 7px; line-height: 1.25;}}
.ut-row {{display:flex; gap: 8px; flex-wrap: wrap;}}
.ut-pill {{display:inline-flex; align-items:center; gap: 8px; border: 1.5px solid {LINE}; border-radius: 999px;
  padding: 7px 14px 7px 8px; font-size: 14px; font-weight: 600;}}
.ut-pill b {{width: 18px; height: 18px; border-radius: 50%; display:inline-block;}}
.ut-pill.plain {{padding-left: 14px; color: {MUTED}; font-weight: 500;}}
.ut-bars {{display:grid; gap: 10px;}}
.ut-bar {{display:grid; grid-template-columns: 74px 1fr 44px; align-items:center; gap: 12px; font-size: 14px;}}
.ut-bar .track {{height: 8px; border-radius: 99px; background: {PAGE}; overflow:hidden;}}
.ut-bar .fill {{height: 100%; border-radius: 99px; background: #C7C7CC;}}
.ut-bar.top {{font-weight: 700;}}
.ut-bar.top .fill {{background: {INK};}}
.ut-bar .pct {{text-align:right; font-variant-numeric: tabular-nums; color: {MUTED};}}
.ut-note {{width:100%; text-align:left; background: #FFF8E6; color: #6B4E00; border-radius: 14px;
  padding: 11px 14px; font-size: 14px; margin-top: 10px; line-height: 1.4;}}

/* details */
#ut-details {{background: #fff !important; border-radius: 28px !important; border: none !important;
  margin-top: 16px; padding: 6px 10px !important;}}
#ut-details > button {{padding: 14px 18px !important;}}
#ut-details button span {{font-weight: 700 !important; font-size: 15px !important;}}
.ut-detail {{display:grid; grid-template-columns: 220px 1fr; gap: 28px; align-items:start; padding: 8px 6px 14px;
  font-size: 15px; line-height: 1.55;}}
.ut-detail img {{width: 220px; border-radius: 18px; display:block;}}
.ut-detail dl {{display:grid; grid-template-columns: auto 1fr; gap: 6px 18px; margin: 0 0 14px;}}
.ut-detail dt {{color: {MUTED};}} .ut-detail dd {{margin:0; font-weight:600; font-variant-numeric: tabular-nums;}}
.ut-detail p {{margin: 0 0 8px; color: {MUTED}; max-width: 46em;}}
@media (max-width: 720px) {{
  .ut-swatches {{grid-template-columns: repeat(3, 1fr);}}
  .ut-detail {{grid-template-columns: 1fr;}}
  .ut-season {{font-size: 52px;}}
}}
"""

# Force the light look regardless of the visitor's system setting.
FORCE_LIGHT = """() => { const u = new URL(window.location);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u); } }"""

HEADER = """
<div id="ut-head">
  <p class="mark"><span></span>Undertone</p>
  <h1>Find your colors.</h1>
  <p>Upload a clear photo of your face. Undertone matches you to a color season and shows the
  colors and metals that suit you.</p>
</div>"""

EMPTY = f'<div class="ut-empty"><div class="ring"></div>Your season will appear here.</div>'


def _data_uri(rgb) -> str:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf).decode()


def _ring(hexes) -> str:
    step = 360 / len(hexes)
    stops = []
    for i, hx in enumerate(hexes):
        a, b = i * step, (i + 1) * step
        stops.append(f"{hx} {a + 1.2:.1f}deg {b - 1.2:.1f}deg, #fff {b - 1.2:.1f}deg {b + 1.2:.1f}deg")
    return f"conic-gradient(from -90deg, #fff 0deg 1.2deg, {', '.join(stops)})"


def result_html(r: dict) -> str:
    pal = r["palette"]
    colors = pal["colors"]
    swatches = "".join(f'<div class="ut-sw"><i style="background:{hx}"></i><span>{n.capitalize()}</span></div>'
                       for n, hx in colors.items())
    metals = ""
    for m in pal["metals"]:
        hi, lo = METAL_COLORS.get(m, ("#eee", "#999"))
        metals += f'<span class="ut-pill"><b style="background:linear-gradient(135deg,{hi},{lo})"></b>{m.capitalize()}</span>'
    avoid = "".join(f'<span class="ut-pill plain">{a.capitalize()}</span>' for a in pal["avoid"])
    probs = sorted(r["probabilities"].items(), key=lambda kv: -kv[1])
    bars = "".join(
        f'<div class="ut-bar{" top" if i == 0 else ""}"><span>{s}</span>'
        f'<div class="track"><div class="fill" style="width:{p * 100:.1f}%"></div></div>'
        f'<span class="pct">{p:.0%}</span></div>' for i, (s, p) in enumerate(probs))
    notes = "".join(f'<div class="ut-note">{w}</div>' for w in r["warnings"])
    return f"""
<div class="ut-result">
  <div class="ut-drape" style="--ring:{_ring(list(colors.values()))}"><img alt="Your face" src="{_data_uri(r['face_crop'])}"></div>
  <p class="ut-you">You're a</p>
  <p class="ut-season">{r['season']}</p>
  <p class="ut-desc">{pal['description']}</p>
  <div class="ut-facts"><span class="ut-fact">{r['undertone'].capitalize()} undertone</span>
    <span class="ut-fact">{r['depth'].capitalize()} depth</span>
    <span class="ut-fact">{r['confidence']:.0%} match</span></div>
  {notes}
  <div class="ut-section"><h3>Colors to wear</h3><div class="ut-swatches">{swatches}</div></div>
  <div class="ut-section"><h3>Metals</h3><div class="ut-row">{metals}</div></div>
  <div class="ut-section"><h3>Go easy on</h3><div class="ut-row">{avoid}</div></div>
  <div class="ut-section"><h3>How close each season was</h3><div class="ut-bars">{bars}</div></div>
</div>"""


def details_html(r: dict) -> str:
    m = r["measured"]
    crop = cv2.resize(draw_regions(r["face_crop"]), (440, 440), interpolation=cv2.INTER_NEAREST)
    agree = "agrees with" if m["season"] == r["season"] else "differs from"
    return f"""
<div class="ut-detail">
  <img alt="Face crop with the measured skin areas outlined" src="{_data_uri(crop)}">
  <div>
    <dl><dt>Measured season</dt><dd>{m['season']}</dd>
        <dt>Lightness (L*)</dt><dd>{m['L']}</dd>
        <dt>Hue angle</dt><dd>{m['hue']}°</dd>
        <dt>Chroma</dt><dd>{m['chroma']}</dd></dl>
    <p>A neural network trained on about 22,000 faces predicts your season from the whole photo.
    Separately, Undertone measures the skin inside the green boxes. Lightness decides light or deep;
    hue angle decides warm (golden, peachy) or cool (pink, rosy). Here the direct measurement {agree} the network.</p>
    <p>Lighting changes how skin looks on camera, so the same face can land in a different season under a warm lamp.</p>
  </div>
</div>"""


def make_app(checkpoint: str):
    def analyze(img):
        if img is None:
            raise gr.Error("Add a photo first: upload one or use your camera.")
        is_crop = max(img.shape[:2]) <= 256   # UTKFace-style crops skip face detection
        r = predict_season(img, checkpoint=checkpoint, detect_face=not is_crop, return_crop=True)
        return result_html(r), details_html(r), gr.update(visible=True)

    examples = pick_examples()
    with gr.Blocks(title="Undertone") as app:
        gr.HTML(HEADER, elem_classes="ut-flush")
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, elem_id="ut-left"):
                img = gr.Image(sources=["upload", "webcam"], type="numpy", show_label=False,
                               height=380, elem_id="ut-photo")
                btn = gr.Button("Find my season", elem_id="ut-go")
                gr.HTML('<p class="ut-tip">Best in daylight, facing a window, with no filters.</p>',
                        elem_classes="ut-flush")
                if examples:
                    gr.HTML('<p class="ut-ex">No photo handy? Try one of these.</p>', elem_classes="ut-flush")
                    gr.Examples(examples, img, label="", elem_id="ut-examples")
            with gr.Column(scale=6, elem_id="ut-right"):
                out = gr.HTML(EMPTY)
        with gr.Accordion("How this result was made", open=False, visible=False, elem_id="ut-details") as acc:
            details = gr.HTML()
        btn.click(analyze, img, [out, details, acc])
        img.clear(lambda: (EMPTY, "", gr.update(visible=False)), None, [out, details, acc])
    return app


def pick_examples():
    """One unseen face per season from the test split, if the data is on this computer."""
    labels, splits = ROOT / "data/labels.csv", ROOT / "data/splits.csv"
    if not (labels.exists() and splits.exists()):
        return []
    df = pd.read_csv(labels).merge(pd.read_csv(splits), on="path")
    df = df[(df["split"] == "test") & (~df["ambiguous"].astype(bool)) & (df["confidence"] > 0.8)]
    df["file"] = df["path"].map(lambda p: p if Path(p).exists() else str(ROOT / p))
    df = df[df["file"].map(lambda p: Path(p).exists())]
    if df.empty:
        return []
    ex = df.groupby("season", group_keys=False).sample(1, random_state=7)
    ex = ex.set_index("season").reindex([s for s in SEASONS if s in set(ex["season"])])
    return ex["file"].tolist()


def build_theme():
    return gr.themes.Base(
        font=[gr.themes.GoogleFont("Figtree"), "system-ui", "-apple-system", "sans-serif"],
        font_mono=["ui-monospace", "monospace"],
    ).set(
        body_background_fill=PAGE, body_text_color=INK, background_fill_primary="#FFFFFF",
        block_background_fill="#FFFFFF", block_border_width="0px", block_shadow="none",
        block_radius="28px", panel_border_width="0px", layout_gap="16px",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ROOT / "runs/exp1/best.pt"))
    ap.add_argument("--share", action="store_true", help="create a temporary public link")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    if not Path(a.checkpoint).exists():
        sys.exit(f"No model at {a.checkpoint}. Train first: python scripts/05_train.py --out runs/exp1")
    make_app(a.checkpoint).launch(share=a.share, server_port=a.port, css=CSS, theme=build_theme(),
                                  js=FORCE_LIGHT)
