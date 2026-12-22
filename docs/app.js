// Undertone in the browser: the photo is cropped to the oval guide, resized,
// and run through the exported model (model.onnx) with ONNX Runtime Web.
// Nothing is uploaded anywhere.

const PALETTES = {
  Spring: { description: "You glow in clear, sunny colors with a golden base. Think coral, peach and fresh green, with gold jewelry close to your face.",
    colors: { "Coral": "#FF7F61", "Peach": "#FFB38A", "Golden yellow": "#F6C445", "Warm turquoise": "#2EC4B6", "Apple green": "#8DC63F", "Poppy red": "#E8473C" },
    neutrals: { "Ivory": "#FFF8E7", "Light camel": "#D8B384", "Warm gray": "#B5A898", "Golden brown": "#8A5A2B" },
    avoid: { "Black": "#111111", "Icy pastels": "#DCE9F5", "Dusty gray": "#9A9AA0" }, metals: ["Yellow gold", "Rose gold"],
    lips: { "Coral": "#F0705A", "Peach": "#F29C7E", "Warm pink": "#E9737E" }, blush: { "Peach": "#F7A88B", "Apricot": "#F4A261" },
    hair: { "Golden blonde": "#D9B26F", "Strawberry blonde": "#D9925B", "Honey highlights": "#C68E4E" } },
  Summer: { description: "Soft, misty colors flatter you most, like lavender, powder blue and dusty rose. Reach for silver, and soft navy instead of black.",
    colors: { "Lavender": "#B8A9D9", "Powder blue": "#A7C7E7", "Rose pink": "#E8A0B4", "Mauve": "#B784A7", "Soft teal": "#6FA3A0", "Raspberry": "#B03A6B" },
    neutrals: { "Soft white": "#F4F4F2", "Soft gray": "#A9A9B3", "Soft navy": "#3F4F75", "Rose brown": "#8E6E6B" },
    avoid: { "Orange": "#F28C28", "Mustard": "#D4A017", "Harsh black": "#0A0A0A" }, metals: ["Silver", "White gold", "Platinum"],
    lips: { "Rose": "#C97B8E", "Berry": "#9C3D5E", "Soft pink": "#E3A1B0" }, blush: { "Cool pink": "#E6A3B8", "Rose": "#D18A9C" },
    hair: { "Ash blonde": "#C9B79C", "Ash brown": "#8A7865", "Cool highlights": "#B8AFA6" } },
  Autumn: { description: "Rich, earthy colors bring your skin to life. Rust, olive and mustard are yours, and cream will always beat stark white.",
    colors: { "Rust": "#B7410E", "Olive": "#708238", "Mustard": "#D4A017", "Terracotta": "#C8643B", "Deep teal": "#22577A", "Forest green": "#2F5233" },
    neutrals: { "Cream": "#F3E5C8", "Camel": "#C19A6B", "Khaki": "#8B7E55", "Chocolate": "#5C3A21" },
    avoid: { "Icy pastels": "#DCE9F5", "Fuchsia": "#D61F8C", "Stark white": "#FFFFFF" }, metals: ["Yellow gold", "Bronze", "Copper"],
    lips: { "Brick": "#9E3B2A", "Terracotta": "#C1633F", "Warm brown": "#8A4B37" }, blush: { "Apricot": "#E09A6A", "Bronze": "#B07849" },
    hair: { "Auburn": "#8E3B1F", "Chestnut": "#6B3A22", "Copper highlights": "#B0562B" } },
  Winter: { description: "You can carry real contrast. Jewel tones like royal blue and emerald look sharp on you, and crisp white and true black both work.",
    colors: { "Royal blue": "#2240A8", "Emerald": "#0B8457", "Fuchsia": "#C2185B", "True red": "#C8102E", "Deep purple": "#4B1E6E", "Icy pink": "#F4D6E4" },
    neutrals: { "Pure white": "#FFFFFF", "True black": "#111111", "Charcoal": "#36454F", "Icy gray": "#DDE3EA" },
    avoid: { "Orange": "#F28C28", "Camel": "#C19A6B", "Muted earth": "#8B7D6B" }, metals: ["Silver", "Platinum", "White gold"],
    lips: { "True red": "#C8102E", "Berry": "#7E1F4A", "Fuchsia": "#C2185B" }, blush: { "Cool pink": "#E37FA2", "Plum": "#8E3B66" },
    hair: { "Deep brown": "#3B2A22", "Blue-black": "#15161C", "Espresso": "#2B1D17" } },
};
const AXES = { Spring: ["Warm", "Light"], Summer: ["Cool", "Light"], Autumn: ["Warm", "Deep"], Winter: ["Cool", "Deep"] };
const METALS = { "Yellow gold": ["#F3D27A", "#B8892B"], "Rose gold": ["#F2C3B3", "#B9796A"], "Silver": ["#F1F2F4", "#9EA3AA"],
  "White gold": ["#F6F4EE", "#B7B2A3"], "Platinum": ["#F2F2F0", "#A9A9A6"], "Bronze": ["#E0A86A", "#8C5A2B"], "Copper": ["#E9A27A", "#97502E"] };
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

const $ = (id) => document.getElementById(id);
const stage = $("stage"), view = $("view"), go = $("go"), result = $("result");
const zoomRow = $("zoomRow"), zoomInput = $("zoom");
const vctx = view.getContext("2d");

let session = null, meta = null;
let source = null;          // HTMLVideoElement or HTMLImageElement
let isVideo = false, stream = null;
let zoom = 1, panX = 0, panY = 0;   // pan in stage pixels
let lastCrop = null;

// ---------- intro: hold the name until the model is ready (at least ~1.7s, at most ~4s) ----------
const introStart = performance.now();
let introEnded = false;
function endIntro() {
  if (introEnded) return;
  introEnded = true;
  const el = $("intro");
  if (!el) return;
  if (reduceMotion()) { el.remove(); document.documentElement.classList.remove("intro-on"); return; }
  setTimeout(() => {
    el.classList.add("done");
    document.documentElement.classList.remove("intro-on");
    setTimeout(() => el.remove(), 950);
  }, Math.max(0, 1700 - (performance.now() - introStart)));
}
setTimeout(endIntro, 4000);

// ---------- model ----------
async function loadModel() {
  try {
    meta = await (await fetch("meta.json")).json();
    session = await ort.InferenceSession.create("model.onnx", { executionProviders: ["wasm"] });
    ort.InferenceSession.create("face_detector.onnx", { executionProviders: ["wasm"] })
      .then((s) => { faceSession = s; if (source) requestCheck(); })
      .catch((e) => console.warn("Face detector unavailable; using the simpler framing check.", e));
    go.textContent = "Find my season";
    updateGo();
    endIntro();
    if (source && !isVideo) render();
    // show this model's real cut-off points in the FAQ
    document.querySelectorAll("[data-meta]").forEach((el) => {
      const v = meta[el.dataset.meta];
      if (typeof v === "number") el.textContent = v.toFixed(1);
    });
  } catch (e) {
    console.error(e);
    go.textContent = "Model failed to load";
    endIntro();
  }
}

function updateGo() { go.disabled = !(session && source); }

// ---------- drawing the photo into a square, with zoom and pan ----------
function srcSize() {
  return isVideo ? [source.videoWidth, source.videoHeight] : [source.naturalWidth, source.naturalHeight];
}

function clampPan(side) {
  const [w, h] = srcSize();
  const s = Math.max(side / w, side / h) * zoom;
  const maxX = Math.max(0, (w * s - side) / 2), maxY = Math.max(0, (h * s - side) / 2);
  panX = Math.min(maxX, Math.max(-maxX, panX));
  panY = Math.min(maxY, Math.max(-maxY, panY));
}

// Draw the current view into ctx (a square of `side` px). Pan is stored in stage px, so rescale it.
function drawSquare(ctx, side, mirror) {
  const [w, h] = srcSize();
  if (!w || !h) return;
  const stageSide = view.clientWidth || side;
  const k = side / stageSide;
  const s = Math.max(side / w, side / h) * zoom;
  ctx.save();
  ctx.clearRect(0, 0, side, side);
  if (mirror) { ctx.translate(side, 0); ctx.scale(-1, 1); }
  // For the mirrored camera, flip the pan so the preview and the analyzed crop show the same region.
  const px = (isVideo ? -panX : panX) * k, py = panY * k;
  ctx.drawImage(source, (side - w * s) / 2 + px, (side - h * s) / 2 + py, w * s, h * s);
  ctx.restore();
}

// ---------- live framing check ----------
// A small face detector (UltraFace, MIT license) finds where the face is, so the hint
// reflects the real framing. Brightness and cheek coverage come from the skin boxes.
let faceSession = null, checkBusy = false, checkAgain = false, analyzing = false, lastCheck = 0;
const chk = document.createElement("canvas"); chk.width = chk.height = 112;
const chkCtx = chk.getContext("2d", { willReadFrequently: true });
const sq240 = document.createElement("canvas"); sq240.width = sq240.height = 240;
const fd = document.createElement("canvas"); fd.width = 320; fd.height = 240;
const fdCtx = fd.getContext("2d", { willReadFrequently: true });

async function detectFace() {
  // the detector wants 320x240: put the square crop in the middle with gray bars on the sides
  drawSquare(sq240.getContext("2d"), 240, false);
  fdCtx.fillStyle = "rgb(127,127,127)"; fdCtx.fillRect(0, 0, 320, 240);
  fdCtx.drawImage(sq240, 40, 0);
  const d = fdCtx.getImageData(0, 0, 320, 240).data, n = 320 * 240, x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    x[i] = (d[i * 4] - 127) / 128; x[n + i] = (d[i * 4 + 1] - 127) / 128; x[2 * n + i] = (d[i * 4 + 2] - 127) / 128;
  }
  const out = await faceSession.run({ input: new ort.Tensor("float32", x, [1, 3, 240, 320]) });
  const sc = out.scores.data, bx = out.boxes.data;
  let best = 0, bi = 0;
  for (let k = 0; k < sc.length / 2; k++) if (sc[2 * k + 1] > best) { best = sc[2 * k + 1]; bi = k; }
  if (best < 0.7) return null;
  const x1 = bx[4 * bi], y1 = bx[4 * bi + 1], x2 = bx[4 * bi + 2], y2 = bx[4 * bi + 3];
  return { cx: (((x1 + x2) / 2) * 320 - 40) / 240, cy: (y1 + y2) / 2, w: ((x2 - x1) * 320) / 240 };
}

function lightStats() {
  const S = 112;
  drawSquare(chkCtx, S, false);
  const d = chkCtx.getImageData(0, 0, S, S).data;
  let nRoi = 0, nSkin = 0, roiY = 0, skinY = 0;
  for (const [x0, y0, x1, y1] of Object.values(meta.skin_regions)) {
    for (let y = Math.floor(y0 * S); y < Math.floor(y1 * S); y++)
      for (let x = Math.floor(x0 * S); x < Math.floor(x1 * S); x++) {
        const i = (y * S + x) * 4, r = d[i], g = d[i + 1], b = d[i + 2];
        const Y = 0.299 * r + 0.587 * g + 0.114 * b, Cr = (r - Y) * 0.713 + 128, Cb = (b - Y) * 0.564 + 128;
        nRoi++; roiY += Y;
        if (Cr >= 130 && Cr <= 180 && Cb >= 75 && Cb <= 135 && Y > 20 && Y < 250) { nSkin++; skinY += Y; }
      }
  }
  return { frac: nSkin / nRoi, dark: roiY / nRoi < 40, bright: nSkin > 0 && skinY / nSkin > 225 };
}

async function frameCheck() {
  if (!source || !meta || !meta.skin_regions) return;
  const L = lightStats();
  let state = null;
  if (L.dark) state = ["warn", "Too dark. Face a window or turn on a light"];
  else if (faceSession) {
    const f = await detectFace();
    if (!f) state = ["warn", "No face found. Center your face in the oval"];
    // centering comes first: zooming in on an off-center face would push it out of the frame
    else if (Math.abs(f.cx - 0.5) > 0.12 || Math.abs(f.cy - 0.53) > 0.13)
      state = ["warn", isVideo ? "Center your face in the oval" : "Drag your face into the oval"];
    else if (f.w < 0.5) state = ["warn", isVideo ? "Move closer so your face fills the oval" : "Zoom in so your face fills the oval"];
    else if (f.w > 0.92) state = ["warn", isVideo ? "A little too close. Back up slightly" : "Zoom out a little"];
    else if (L.frac < 0.45) state = ["warn", "Move hair or anything covering your cheeks"];
  } else if (L.frac < 0.6) state = ["warn", "Move closer so your face fills the oval"];   // detector not loaded: skin-box fallback
  if (!state) state = L.bright ? ["warn", "Too bright. Step out of direct light"] : ["ok", "Looks good"];
  if (!source) return;
  $("check").className = "check " + state[0];
  $("checkText").textContent = state[1];
}

function requestCheck() {
  if (analyzing) return;
  if (checkBusy) { checkAgain = true; return; }
  checkBusy = true;
  frameCheck().catch(console.error).finally(() => {
    checkBusy = false;
    if (checkAgain) { checkAgain = false; requestCheck(); }
  });
}

function render() {
  const side = Math.round(view.clientWidth * devicePixelRatio);
  if (view.width !== side) { view.width = side; view.height = side; }
  if (source) {
    clampPan(view.clientWidth);
    drawSquare(vctx, side, isVideo);
    const now = performance.now();
    if (!isVideo || now - lastCheck > 350) { lastCheck = now; requestCheck(); }
  }
  if (isVideo) requestAnimationFrame(render);
}

function setSource(el, video, startZoom = 1) {
  $("details").hidden = true;
  source = el; isVideo = video; zoom = startZoom; panX = 0; panY = 0;
  zoomInput.value = startZoom;
  zoomRow.hidden = false;
  stage.classList.add("has-photo");
  updateGo();
  render();
}

// ---------- camera ----------
$("camBtn").addEventListener("click", async () => {
  stopCamera();
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 1280 } }, audio: false });
    const v = document.createElement("video");
    v.playsInline = true; v.muted = true; v.srcObject = stream;
    await v.play();
    setSource(v, true, 1);   // start unzoomed; the framing hint tells people to move closer
  } catch (e) {
    console.error(e);
    showNote("Camera blocked or unavailable. Allow camera access in your browser, or upload a photo instead.");
  }
});

function stopCamera() {
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
}

// ---------- upload ----------
$("file").addEventListener("change", (e) => {
  const f = e.target.files && e.target.files[0];
  if (!f) return;
  stopCamera();
  const img = new Image();
  img.onload = () => { setSource(img, false); URL.revokeObjectURL(img.src); };
  img.src = URL.createObjectURL(f);
  e.target.value = "";
});

// ---------- zoom and drag ----------
zoomInput.addEventListener("input", () => { zoom = parseFloat(zoomInput.value); if (!isVideo) render(); });
let drag = null;
stage.addEventListener("pointerdown", (e) => {
  if (!source) return;
  drag = { x: e.clientX, y: e.clientY, px: panX, py: panY };
  stage.setPointerCapture(e.pointerId);
});
stage.addEventListener("pointermove", (e) => {
  if (!drag) return;
  const dx = e.clientX - drag.x;
  panX = drag.px + dx;
  panY = drag.py + (e.clientY - drag.y);
  if (!isVideo) render();
});
stage.addEventListener("pointerup", () => { drag = null; });
stage.addEventListener("pointercancel", () => { drag = null; });
window.addEventListener("resize", () => { if (source && !isVideo) render(); });

// ---------- inference ----------
go.addEventListener("click", async () => {
  if (!session || !source) return;
  go.disabled = true; go.textContent = "Analyzing…";
  analyzing = true;
  while (checkBusy) await new Promise((r) => setTimeout(r, 20));
  const t0 = performance.now();
  go.textContent = "Reading your colors…";
  stage.classList.add("reading");
  $("pip").hidden = true;
  try {
    const size = meta.img_size;
    const c = document.createElement("canvas");
    c.width = size; c.height = size;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    drawSquare(ctx, size, false);
    const { data } = ctx.getImageData(0, 0, size, size);

    const n = size * size, x = new Float32Array(3 * n);
    let satSum = 0;
    for (let i = 0; i < n; i++) {
      const r = data[i * 4] / 255, g = data[i * 4 + 1] / 255, b = data[i * 4 + 2] / 255;
      x[i] = (r - MEAN[0]) / STD[0];
      x[n + i] = (g - MEAN[1]) / STD[1];
      x[2 * n + i] = (b - MEAN[2]) / STD[2];
      const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
      satSum += mx > 0 ? (mx - mn) / mx : 0;
    }
    const out = await session.run({ image: new ort.Tensor("float32", x, [1, 3, size, size]) });
    const logits = Array.from(out.logits.data);
    const m = Math.max(...logits), ex = logits.map((v) => Math.exp(v - m)), sum = ex.reduce((a, b) => a + b, 0);
    const probs = ex.map((v) => v / sum);

    const preview = document.createElement("canvas");
    preview.width = 400; preview.height = 400;
    drawSquare(preview.getContext("2d"), 400, isVideo);
    lastCrop = preview.toDataURL("image/jpeg", 0.9);
    const skin = meta.skin_regions ? measureSkin(data, size) : null;   // older meta.json: skip the details panel
    const wait = 1100 - (performance.now() - t0);
    if (wait > 0 && !reduceMotion()) await new Promise((r) => setTimeout(r, wait));
    lastRun = { probs, meanSat: satSum / n, skin, data: new Uint8ClampedArray(data), size };
    const predicted = showResult(probs, satSum / n, skin);
    track(`result/${predicted.toLowerCase()}`, `Result: ${predicted}`);
    if (skin) showDetails(skin, predicted);
  } catch (e) {
    console.error(e);
    showNote("Something went wrong while analyzing. Try another photo.");
  } finally {
    go.disabled = false; go.textContent = "Find my season";
    stage.classList.remove("reading");
    analyzing = false;
  }
});


// ---------- direct skin measurement (same method as undertone/skin.py) ----------
// Cheeks + forehead boxes, keep skin-colored pixels (YCrCb rule), convert to CIELAB,
// drop the darkest/brightest 10%, take medians. Lightness -> light/deep, hue angle -> warm/cool.
function srgbToLab(r, g, b) {
  const lin = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
  const R = lin(r), G = lin(g), B = lin(b);
  const X = (0.412453 * R + 0.357580 * G + 0.180423 * B) / 0.95047;
  const Y = 0.212671 * R + 0.715160 * G + 0.072169 * B;
  const Z = (0.019334 * R + 0.119193 * G + 0.950227 * B) / 1.08883;
  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(X), fy = f(Y), fz = f(Z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

function median(arr) {
  const a = Float64Array.from(arr).sort();
  const m = a.length >> 1;
  return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2;
}

function percentile(sorted, q) {   // numpy's default (linear) percentile
  const pos = (sorted.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function measureSkin(data, size) {
  const inRoi = new Uint8Array(size * size), isSkin = new Uint8Array(size * size);
  for (const [x0, y0, x1, y1] of Object.values(meta.skin_regions)) {
    for (let y = Math.floor(y0 * size); y < Math.floor(y1 * size); y++)
      for (let x = Math.floor(x0 * size); x < Math.floor(x1 * size); x++) inRoi[y * size + x] = 1;
  }
  let nRoi = 0, nSkin = 0;
  for (let i = 0; i < size * size; i++) {
    if (!inRoi[i]) continue;
    nRoi++;
    const r = data[i * 4], g = data[i * 4 + 1], b = data[i * 4 + 2];
    const Y = 0.299 * r + 0.587 * g + 0.114 * b;
    const Cr = (r - Y) * 0.713 + 128, Cb = (b - Y) * 0.564 + 128;
    if (Cr >= 130 && Cr <= 180 && Cb >= 75 && Cb <= 135 && Y > 20 && Y < 250) { isSkin[i] = 1; nSkin++; }
  }
  const useAll = nSkin < 50;
  const labs = [];
  for (let i = 0; i < size * size; i++) {
    if (!inRoi[i] || (!useAll && !isSkin[i])) continue;
    labs.push(srgbToLab(data[i * 4] / 255, data[i * 4 + 1] / 255, data[i * 4 + 2] / 255));
  }
  const Ls = Float64Array.from(labs.map((v) => v[0])).sort();
  const lo = percentile(Ls, 0.10), hi = percentile(Ls, 0.90);
  let kept = labs.filter((v) => v[0] >= lo && v[0] <= hi);
  if (kept.length < 10) kept = labs;
  const L = median(kept.map((v) => v[0])), a = median(kept.map((v) => v[1])), b = median(kept.map((v) => v[2]));
  const hue = Math.atan2(b, a) * 180 / Math.PI, chroma = Math.hypot(a, b);
  const warm = hue >= meta.hue_thresh, light = L >= meta.L_thresh;
  const season = light ? (warm ? "Spring" : "Summer") : (warm ? "Autumn" : "Winter");

  // overlay like the Python draw_regions(): magenta = skipped as non-skin, green boxes = sampled areas
  const ov = new ImageData(new Uint8ClampedArray(data), size, size);
  for (let i = 0; i < size * size; i++) {
    if (inRoi[i] && !isSkin[i]) {
      ov.data[i * 4] = 0.4 * ov.data[i * 4] + 0.6 * 255;
      ov.data[i * 4 + 1] = 0.4 * ov.data[i * 4 + 1];
      ov.data[i * 4 + 2] = 0.4 * ov.data[i * 4 + 2] + 0.6 * 255;
    }
  }
  const c = document.createElement("canvas"); c.width = size; c.height = size;
  const cx = c.getContext("2d"); cx.putImageData(ov, 0, 0);
  cx.strokeStyle = "#00FF00"; cx.lineWidth = 1;
  for (const [x0, y0, x1, y1] of Object.values(meta.skin_regions))
    cx.strokeRect(Math.floor(x0 * size) + 0.5, Math.floor(y0 * size) + 0.5, Math.floor(x1 * size) - Math.floor(x0 * size), Math.floor(y1 * size) - Math.floor(y0 * size));
  return { L, hue, chroma, season, skinFrac: nRoi ? nSkin / nRoi : 0, overlay: c.toDataURL("image/png") };
}

function showDetails(m, predicted) {
  const agree = m.season === predicted ? "matches" : "differs from";
  $("detailBody").innerHTML = `
    <img alt="Your photo with the measured skin areas outlined in green" src="${m.overlay}">
    <div>
      <dl><dt>Measured season</dt><dd>${m.season.toLowerCase()}</dd>
          <dt>Lightness (L*)</dt><dd>${m.L.toFixed(2)}</dd>
          <dt>Hue angle</dt><dd>${m.hue.toFixed(2)}°</dd>
          <dt>Chroma</dt><dd>${m.chroma.toFixed(2)}</dd></dl>
      <p>Your season comes from a CNN trained on about 22,000 faces. The green boxes are a separate skin measurement: lightness sets light or deep, and hue angle sets warm or cool. It ${agree} your result.</p>
      <p>Magenta marks pixels that were skipped because they aren't skin.</p>
    </div>`;
  $("details").hidden = false;
}

let lastRun = null;   // kept so other seasons can be previewed without re-running the model

// ---------- result ----------
function ringSVG(pal) {
  const items = Object.entries(pal.colors), n = items.length, R = 170, r = 140, gap = 1.3;
  const pt = (rad, deg) => { const a = (deg * Math.PI) / 180; return `${(170 + rad * Math.cos(a)).toFixed(2)} ${(170 + rad * Math.sin(a)).toFixed(2)}`; };
  const segs = items.map(([name, hex], i) => {
    const a0 = -90 + (i * 360) / n + gap, a1 = -90 + ((i + 1) * 360) / n - gap;
    return `<path class="seg" d="M${pt(R, a0)} A${R} ${R} 0 0 1 ${pt(R, a1)} L${pt(r, a1)} A${r} ${r} 0 0 0 ${pt(r, a0)}Z" fill="${hex}" data-hex="${hex}" data-name="${esc(name)}"><title>${esc(name)}</title></path>`;
  });
  return `<svg class="ring" viewBox="0 0 340 340">${segs.join("")}</svg>`;
}

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const tap = (n, h, i, cls = "sw") =>
  `<button type="button" class="${cls}" style="--i:${i}" data-hex="${h}" data-name="${esc(n)}" aria-pressed="false"><i style="background-color:${h}"></i><span>${esc(n)}</span></button>`;
const swatchGrid = (obj) => Object.entries(obj).map(([n, h], i) => tap(n, h, i)).join("");
const chips = (obj) => Object.entries(obj).map(([n, h]) => `<span class="chip"><b style="background:${h}"></b>${esc(n)}</span>`).join("");
const drapeHTML = (pal) => `
  <div class="drape">
    ${ringSVG(pal)}
    <div class="drape-fill" title="Back to your palette"></div>
    <img alt="Your photo" src="${lastCrop}"><span class="drape-label"></span>
  </div>`;

function showResult(probs, meanSat, skin, view = null) {
  const classes = meta.classes;
  const order = probs.map((p, i) => [classes[i], p]).sort((a, b) => b[1] - a[1]);
  const [actual] = order[0];
  const previewing = !!view && view !== actual;
  const season = previewing ? view : actual;
  const conf = probs[classes.indexOf(season)];
  const pal = PALETTES[season], [tone, depth] = AXES[season];
  const name = season.toLowerCase();

  const notes = [];
  if (!previewing) {
  if (meanSat < 0.08) notes.push("This photo looks black-and-white or washed out, so undertone can't be judged reliably.");
  if (conf < 0.5) notes.push("Low confidence. Try a photo facing a window in daylight.");
  const framed = !skin || skin.skinFrac >= 0.6;
  if (!framed) notes.push("Your face may not fill the oval. Zoom in until your hairline and chin touch it, then try again.");
  if (framed && skin && skin.season !== season)
    notes.push(`The direct skin measurement suggests ${skin.season.toLowerCase()}. Lighting may be affecting the photo.`);
  }

  const metals = pal.metals.map((m) => {
    const [a, b] = METALS[m], grad = `linear-gradient(135deg, ${a}, ${b} 55%, ${a})`;
    return `<li><button type="button" class="sw-pill metal" data-hex="${b}" data-bg="${grad}" data-name="${esc(m)}" aria-pressed="false"><i style="background:${grad}"></i><span>${esc(m)}</span></button></li>`;
  }).join("");
  const avoid = Object.entries(pal.avoid).map(([n, h]) =>
    `<li><button type="button" class="sw-pill" data-hex="${h}" data-name="${esc(n)}" aria-pressed="false"><i style="background-color:${h}"></i><span>${esc(n)}</span></button></li>`).join("");
  const bars = order.map(([s, p], i) => `<button type="button" class="bar${i === 0 ? " top" : ""}${s === season ? " viewing" : ""}" data-season="${s}" aria-pressed="${s === season}"><span>${s}</span><span class="track"><span class="fill" style="width:${(p * 100).toFixed(1)}%"></span></span><span class="pct">${Math.round(p * 100)}%</span></button>`).join("");

  document.body.dataset.season = name;
  result.innerHTML = `
    <div class="res">
      <div class="res-photo">
        ${drapeHTML(pal)}
        <p class="photo-cap">Tap any color to drape it.</p>
        <button type="button" class="save" id="saveBtn">Save as image</button>
      </div>
      <div class="res-body">
        ${previewing
          ? `<p class="you">Previewing <button type="button" class="back" id="backBtn">Back to my result</button></p>`
          : `<p class="you">You're a</p>`}
        <h2 class="season">${name}</h2>
        <p class="desc">${esc(pal.description)}</p>
        <dl class="stats"><div><dt>Undertone</dt><dd>${tone}</dd></div><div><dt>Depth</dt><dd>${depth}</dd></div><div><dt>Match</dt><dd>${Math.round(conf * 100)}%</dd></div></dl>
        ${notes.map((t) => `<p class="note">${esc(t)}</p>`).join("")}

        <section class="block">
          <div class="block-head"><h3>Colors to wear</h3></div>
          <div class="swatches">${swatchGrid(pal.colors)}</div>
        </section>
        <section class="block"><div class="block-head"><h3>Neutrals</h3></div><div class="swatches">${swatchGrid(pal.neutrals)}</div></section>
        <div class="cols">
          <section class="block"><div class="block-head"><h3>Metals</h3></div><ul class="list">${metals}</ul></section>
          <section class="block"><div class="block-head"><h3>Go easy on</h3></div><ul class="list avoid">${avoid}</ul></section>
        </div>
        <section class="block"><div class="block-head"><h3>Makeup and hair</h3></div>
          <dl class="looks"><dt>Lips</dt><dd>${chips(pal.lips)}</dd><dt>Blush</dt><dd>${chips(pal.blush)}</dd><dt>Hair</dt><dd>${chips(pal.hair)}</dd></dl>
        </section>
        <section class="block"><div class="block-head"><h3>How close each season was</h3><span class="aside">Tap one to preview it</span></div><div class="bars">${bars}</div></section>
      </div>
    </div>`;
  $("outcome").hidden = false;

  // a mini copy of the drape that stays pinned on phones while you scroll through the colors
  $("pip").innerHTML = drapeHTML(pal);
  drapeState.left = null;
  applyDrape();
  moveTabInd();
  $("outcome").scrollIntoView({ behavior: reduceMotion() ? "auto" : "smooth", block: "start" });
  return actual;
}

const reduceMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// anonymous usage counts (GoatCounter). Only event names like "result/summer" are sent, never the photo.
// GoatCounter skips localhost, so testing locally doesn't add to the numbers.
function track(path, title) {
  try { if (window.goatcounter && window.goatcounter.count) window.goatcounter.count({ path, title: title || path, event: true }); }
  catch (e) { /* counting is optional; never let it break the app */ }
}

// ---------- draping: tap a color to try it on; on desktop, hovering previews it ----------
const drapeState = { left: null, hover: null, ringHover: null };
const same = (a, b) => !!a && !!b && a.name === b.name && a.hex === b.hex;

function applyDrape() {
  const locked = drapeState.left, shown = drapeState.hover || locked;
  document.querySelectorAll(".drape").forEach((d) => {
    const label = d.querySelector(".drape-label"), fill = d.querySelector(".drape-fill");
    if (shown) fill.style.background = shown.bg || shown.hex;
    fill.classList.toggle("on", !!shown);
    const text = shown || drapeState.ringHover;
    if (text) label.textContent = text.name;
    label.classList.toggle("on", !!text);
  });
  result.querySelectorAll("[data-hex]").forEach((b) => {
    if (b.tagName === "BUTTON") b.setAttribute("aria-pressed", String(same(locked, { name: b.dataset.name, hex: b.dataset.hex })));
  });
}

const item = (el) => ({ name: el.dataset.name, hex: el.dataset.hex, bg: el.dataset.bg });
const canHover = () => window.matchMedia("(hover: hover) and (pointer: fine)").matches;

result.addEventListener("click", (e) => {
  if (e.target.closest("#saveBtn")) { saveCard(); track("save-image", "Saved palette image"); return; }
  if (e.target.closest("#backBtn")) { showResult(lastRun.probs, lastRun.meanSat, lastRun.skin); return; }
  const bar = e.target.closest(".bar[data-season]");
  if (bar && lastRun) { showResult(lastRun.probs, lastRun.meanSat, lastRun.skin, bar.dataset.season); return; }
  if (e.target.closest(".drape-fill.on")) { drapeState.left = drapeState.hover = null; applyDrape(); return; }
  const b = e.target.closest("[data-hex]");
  if (!b) return;
  drapeState.left = same(drapeState.left, item(b)) ? null : item(b);
  drapeState.hover = null;
  applyDrape();
  updatePip();
});
result.addEventListener("pointerover", (e) => {
  if (e.pointerType !== "mouse" || !canHover()) return;
  const b = e.target.closest(".sw, .sw-pill"), seg = e.target.closest(".res .seg");
  if (b) { drapeState.hover = item(b); applyDrape(); }
  else if (seg) { drapeState.ringHover = item(seg); applyDrape(); }
});
result.addEventListener("pointerout", (e) => {
  const from = e.target.closest(".sw, .sw-pill, .res .seg");
  if (!from || (e.relatedTarget && from.contains(e.relatedTarget))) return;
  drapeState.hover = drapeState.ringHover = null;
  applyDrape();
});

// ---------- save your season as an image ----------
async function saveCard() {
  const season = document.body.dataset.season, pal = PALETTES[season[0].toUpperCase() + season.slice(1)];
  const css = getComputedStyle(document.body), v = (k) => css.getPropertyValue(k).trim();
  const W = 1080, H = 1350, c = document.createElement("canvas"); c.width = W; c.height = H;
  const g = c.getContext("2d");
  await document.fonts.ready;
  const img = new Image(); img.src = lastCrop; await img.decode();
  g.fillStyle = v("--bg"); g.fillRect(0, 0, W, H);
  g.fillStyle = v("--ink"); g.font = '600 34px "Schibsted Grotesk", sans-serif'; g.textAlign = "left";
  g.fillText("Undertone", 80, 110);
  // ring and photo
  const cx = W / 2, cy = 480, R = 300, r = 250, cols = Object.values(pal.colors), step = (Math.PI * 2) / cols.length, gap = 0.022;
  cols.forEach((hex, i) => {
    const a0 = -Math.PI / 2 + i * step + gap, a1 = -Math.PI / 2 + (i + 1) * step - gap;
    g.beginPath(); g.arc(cx, cy, R, a0, a1); g.arc(cx, cy, r, a1, a0, true); g.closePath(); g.fillStyle = hex; g.fill();
  });
  g.save(); g.beginPath(); g.arc(cx, cy, r - 12, 0, Math.PI * 2); g.clip();
  g.drawImage(img, cx - (r - 12), cy - (r - 12), (r - 12) * 2, (r - 12) * 2); g.restore();
  // season name
  g.textAlign = "center"; g.fillStyle = v("--muted"); g.font = '400 36px "Schibsted Grotesk", sans-serif';
  g.fillText("I'm a", cx, 880);
  g.fillStyle = v("--accent") || v("--ink"); g.font = '400 150px "Newsreader", Georgia, serif';
  g.fillText(season, cx, 1010);
  // swatches
  const S = 112, sg = 22, x0 = cx - (cols.length * S + (cols.length - 1) * sg) / 2;
  Object.entries(pal.colors).forEach(([name, hex], i) => {
    const x = x0 + i * (S + sg), y = 1080;
    g.fillStyle = hex; g.beginPath(); g.roundRect(x, y, S, S, 14); g.fill();
    g.fillStyle = v("--muted"); g.font = '400 22px "Schibsted Grotesk", sans-serif'; g.fillText(name, x + S / 2, y + S + 36);
  });
  const host = location.hostname.endsWith("github.io") ? location.host + location.pathname.replace(/\/$/, "") : "";
  if (host) { g.fillStyle = v("--muted"); g.font = '400 24px "Schibsted Grotesk", sans-serif'; g.fillText(host, cx, H - 50); }
  c.toBlob((blob) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = `undertone-${season}.png`;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }, "image/png");
}

// on phones, show the pinned mini drape once the big one has scrolled away and the results are on screen
function updatePip() {
  const pip = $("pip"), big = result.querySelector(".drape");
  if (!big || !pip.firstElementChild) { pip.hidden = true; return; }
  const mobile = window.matchMedia("(max-width: 760px)").matches;
  const br = big.getBoundingClientRect(), rr = result.getBoundingClientRect();
  pip.hidden = !(mobile && br.bottom < 0 && rr.bottom > 160);
}
window.addEventListener("scroll", updatePip, { passive: true });
window.addEventListener("resize", updatePip);
$("pip").addEventListener("click", () => result.querySelector(".drape").scrollIntoView({ behavior: "smooth", block: "center" }));

function showNote(text) {
  $("outcome").hidden = false;
  $("details").hidden = true;
  result.innerHTML = `<p class="notice">${esc(text)}</p>`;
}

// ---------- tabs ----------
function route() {
  const faq = location.hash === "#faq";
  $("viewMain").hidden = faq; $("viewFaq").hidden = !faq;
  $("tabMain").toggleAttribute("aria-current", !faq); $("tabFaq").toggleAttribute("aria-current", faq);
  if (faq) $("tabFaq").setAttribute("aria-current", "page"); else $("tabMain").setAttribute("aria-current", "page");
  moveTabInd();
  window.scrollTo(0, 0);
  if (faq && lastView !== "faq") track("faq", "Opened FAQ");
  lastView = faq ? "faq" : "main";
}
let lastView = null;
function moveTabInd() {
  const a = document.querySelector('.tab[aria-current="page"]'), ind = $("tabInd");
  ind.style.width = a.offsetWidth + "px";
  ind.style.transform = `translateX(${a.offsetLeft}px)`;
}
window.addEventListener("resize", moveTabInd);
document.fonts && document.fonts.ready.then(moveTabInd);
setTimeout(() => $("tabInd").classList.add("ready"), 50);

// dropdowns open and close smoothly instead of snapping
document.querySelectorAll("details").forEach((d) => {
  const sum = d.querySelector("summary");
  sum.addEventListener("click", (e) => {
    if (reduceMotion()) return;
    e.preventDefault();
    if (d._anim) d._anim.cancel();
    const cs = getComputedStyle(d);
    const closedH = sum.offsetHeight + parseFloat(cs.paddingTop) + parseFloat(cs.paddingBottom);
    const start = d.offsetHeight, closing = d.open;
    if (!closing) d.open = true;
    const end = closing ? closedH : d.offsetHeight;
    d.style.overflow = "hidden";
    d._anim = d.animate({ height: [start + "px", end + "px"] }, { duration: 280, easing: "cubic-bezier(.2,.8,.2,1)" });
    d._anim.onfinish = () => { if (closing) d.open = false; d.style.overflow = ""; d._anim = null; };
    d._anim.oncancel = () => { d.style.overflow = ""; };
  });
});
$("tabMain").addEventListener("click", (e) => { e.preventDefault(); history.pushState(null, "", location.pathname + location.search); route(); });
window.addEventListener("hashchange", route);
window.addEventListener("popstate", route);
route();

// ---------- link to the GitHub repo when hosted on GitHub Pages ----------
(function setRepoLink() {
  const a = $("repoLink");
  const host = location.hostname;
  if (host.endsWith(".github.io")) {
    const user = host.split(".")[0], repo = location.pathname.split("/").filter(Boolean)[0];
    if (repo) { a.href = `https://github.com/${user}/${repo}`; return; }
  }
  a.closest("p").hidden = true;
})();

render();
loadModel();
