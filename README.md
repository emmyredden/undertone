# Undertone

**Seasonal color analysis from one selfie.** Undertone matches you to a color season (spring, summer, autumn or winter) and lets you try each recommended color on your own photo.

**Give it a try! :** https://emmyredden.github.io/undertone/

![Undertone: framing check, result, and draping colors on your photo](media/demo.webp)

Note : The model runs entirely in your browser, so photos are never uploaded.

---

## Why I built it

Color analysis has become super popular, and is something I've always wanted to try. But there's one big thing holding me back, 
in-person sessions are incredibly hard to come by and can cost hundreds of dollars.
So... I wanted to see whether or not I could recreate this procedure: to develop a model that could give a useful answer from a single photo!

## How it works

1. **Labels from skin color.** No public dataset has expert color-season labels, so I built a pipeline that labels faces automatically. It samples the cheeks and forehead of each of ~23,000 [UTKFace](https://susanqq.github.io/UTKFace/) photos, keeps only skin-colored pixels, and measures them in CIELAB color space.
   - **Lightness (L\*)** decides light vs. deep (cut-off fitted at 61.0).
   - **Hue angle** decides warm vs. cool (cut-off fitted at 51.1°).

   Grayscale and color-cast photos (1,031 of them) were excluded, and faces too close to a cut-off were left out of training.
2. **A CNN that learns from the whole face.** I fine-tuned an ImageNet-pretrained ResNet18 with two heads: one classifies the season, and one predicts the skin measurements as an auxiliary target. Training used a 70/15/15 split, stratified by season and race.
3. **A web app.** The trained model is exported to ONNX and runs in the browser with ONNX Runtime Web, hosted for free on GitHub Pages.

|            | **warm** | **cool** |
|------------|----------|----------|
| **light**  | Spring   | Summer   |
| **deep**   | Autumn   | Winter   |

## Results

Measured on 3,401 held-out test photos:

| Model | Accuracy | Cohen's κ | Accuracy away from season boundaries |
|---|---|---|---|
| First model | 91.5% | 0.89 | 98.0% |
| Lighting-robust model (**used in the app**) | 88.0% | 0.84 | 95.0% |

(Note: These numbers measure agreement with my labeling pipeline, not with a professional color analyst).

## What I found

**1. Lighting was the biggest failure point.** I re-lit the same test faces (darker, brighter, warmer, cooler) and counted how often the predicted season changed. Up to 47% of predictions flipped. Retraining with simulated lighting changes cut flips by 20–44%:

| Lighting change | First model | Lighting-robust model |
|---|---|---|
| Darker | 46.8% flipped | 32.5% |
| Brighter | 35.5% | 24.6% |
| Warm lamp | 22.5% | 17.9% |
| Cool light | 17.7% | 10.0% |

The robust model scores lower overall (88% vs. 91.5%), but I chose it for the app because real selfies are never taken in perfect light.

**2. The labels carried a skin-tone bias.** Accuracy was fairly even across six ITA skin-tone groups (85–95%). However, faces in the two darkest groups were never assigned spring or summer. The cause was my own labeling rule: it judged light vs. deep from skin lightness alone, so deeper skin always landed in a "deep" season. Human color analysts don't work that way. The planned fix is to also use the contrast between hair, eyes and skin.

## The web app

- **Runs on-device:** no backend, no hosting cost, and photos never leave the browser.
- **4x smaller model:** int8 weight quantization shrinks the download from 45 MB to 11 MB. The compressed model was kept only after it matched the original's predictions on the test set (see `scripts/10_shrink_model.py`).
- **Live framing feedback:** a small on-device face detector checks, several times a second, that your face fills the oval and is well lit, before the season model runs. In my own testing, poor framing was a common cause of wrong results.
- **Privacy-friendly usage stats:** anonymous counts of visits and results by season ([GoatCounter](https://www.goatcounter.com/), no cookies), never photos.
- **Interactive results:** tap any color, neutral or metal to drape it around your photo, preview other seasons, and save your palette as an image.

## Limitations and next steps

- Labels come from a measurement rule, not expert analysts, so the model can only be as right as the rule.
- Fix the skin-tone bias by adding hair/eye contrast to the definition of depth.
- Move from 4 seasons to the 12-season system, using chroma (already measured) to split clear vs. soft.

## Run it yourself

```bash
pip install -r requirements.txt
# UTKFace is not included (non-commercial research license). Download it into data/UTKFace.

python scripts/01_extract_skin.py --data-dir data/UTKFace   # measure skin color
python scripts/02_make_labels.py                             # turn measurements into seasons
python scripts/05_train.py --out runs/exp2_lightaug --light-aug
python scripts/06_evaluate.py --run runs/exp2_lightaug       # accuracy, skin-tone and lighting reports

python scripts/09_export_web.py --run runs/exp2_lightaug     # export to docs/ for the website
python scripts/10_shrink_model.py                            # compress the model
cd docs && python -m http.server 8000                        # open http://localhost:8000
```

## Project layout

```
undertone/      the library: skin measurement, labeling, model, prediction
scripts/        one script per step: measure, label, train, evaluate, export
docs/           the website (HTML/CSS/JS + the ONNX models), served by GitHub Pages
legacy/demo/    the first demo (Gradio), kept for reference; the web app in docs/ replaced it
tests/          synthetic faces for testing the pipeline without the real dataset
```

## Credits

- Built by Emmy Redden
- Face dataset: [UTKFace](https://susanqq.github.io/UTKFace/) (non-commercial research use; images are not included in this repo).
- Framing check: [Ultra-Light-Fast-Generic-Face-Detector-1MB](https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB) by Linzaer, MIT License.
- In-browser inference: [ONNX Runtime Web](https://onnxruntime.ai/).
