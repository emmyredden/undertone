"""Goal 4: how well does it work, and for whom?

    python scripts/06_evaluate.py --run runs/exp1

Writes runs/exp1/eval/report.md plus CSVs and charts:
  * overall accuracy / macro-F1 / kappa on the held-out test split
  * broken down by skin tone (ITA category), race, age group, gender,
    exposure and color cast of the photo
  * lighting stress test: re-shoot the same faces darker/brighter/warmer/cooler
    and count how often the season flips (the true season shouldn't change)
  * agreement with YOUR hand labels (the most honest accuracy number)
"""
import argparse
from pathlib import Path

import _common  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from undertone.labels import season_from_values
from undertone.model import build_transforms, load_checkpoint, pick_device
from undertone.skin import load_rgb, measure_skin

# Standard ITA skin-tone categories (Chardon et al.)
ITA_BINS = [-90, -30, 10, 28, 41, 55, 90]
ITA_LABELS = ["dark", "brown", "tan", "intermediate", "light", "very light"]

PERTURB = {
    "darker (x0.7)": lambda x: x * 0.7,
    "brighter (x1.3)": lambda x: x * 1.3,
    "warm light": lambda x: x * np.array([1.10, 1.0, 0.88]),
    "cool light": lambda x: x * np.array([0.90, 1.0, 1.12]),
}


@torch.no_grad()
def predict_arrays(model, tf, imgs, device, batch=64):
    probs = []
    for i in range(0, len(imgs), batch):
        x = torch.stack([tf(Image.fromarray(im)) for im in imgs[i:i + batch]]).to(device)
        probs.append(torch.softmax(model(x)[0], 1).cpu().numpy())
    return np.concatenate(probs)


def group_table(df, col):
    rows = []
    for g, d in df.groupby(col, observed=True):
        rows.append({col: g, "n": len(d), "accuracy": accuracy_score(d["season"], d["pred"]),
                     "macro_f1": f1_score(d["season"], d["pred"], average="macro")})
    return pd.DataFrame(rows)


def bar_chart(t, col, title, path):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    xs = t[col].astype(str)
    ax.bar(xs, t["accuracy"], color=_common.BAR_COLOR, width=0.6)
    for x, v, n in zip(xs, t["accuracy"], t["n"]):
        ax.text(x, v + 0.01, f"{v:.0%}\nn={n}", ha="center", va="bottom", fontsize=8, color="#333333")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Accuracy")
    ax.set_title(title, fontsize=11)
    _common.style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def md(df):
    return df.to_markdown(index=False, floatfmt=".3f")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/exp1")
    ap.add_argument("--labels", default="data/labels.csv")
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--hand", default="data/hand_labels.csv")
    ap.add_argument("--stress-n", type=int, default=1000)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    out = Path(a.run) / "eval"; out.mkdir(parents=True, exist_ok=True)
    device = pick_device(a.device)
    model, ckpt = load_checkpoint(Path(a.run) / "best.pt", device)
    tf = build_transforms(ckpt["img_size"], train=False)
    classes = ckpt["classes"]
    wb = ckpt.get("white_balance", False)

    df = pd.read_csv(a.labels).merge(pd.read_csv(a.splits), on="path")
    test = df[df["split"] == "test"].reset_index(drop=True)
    imgs = [load_rgb(p) for p in test["path"]]
    probs = predict_arrays(model, tf, imgs, device)
    test["pred"] = [classes[i] for i in probs.argmax(1)]
    test["pred_conf"] = probs.max(1)

    test["skin_tone_ITA"] = pd.cut(test["ita"], ITA_BINS, labels=ITA_LABELS)
    test["exposure"] = pd.qcut(test["img_L"], 3, labels=["dim", "normal", "bright"], duplicates="drop")
    test["color_cast"] = pd.qcut(test["img_b"], 3, labels=["bluish", "neutral", "yellowish"], duplicates="drop")
    test.to_csv(out / "test_predictions.csv", index=False)

    acc = accuracy_score(test["season"], test["pred"])
    f1 = f1_score(test["season"], test["pred"], average="macro")
    kap = cohen_kappa_score(test["season"], test["pred"])
    clear = test[~test["ambiguous"].astype(bool)]
    _common.plot_confusion(confusion_matrix(test["season"], test["pred"], labels=classes), classes,
                           "Model vs measured labels (test)", out / "confusion_test.png")

    lines = ["# Undertone evaluation", "",
             f"Checkpoint: `{Path(a.run) / 'best.pt'}` ({ckpt['arch']}, epoch {ckpt['epoch']})", "",
             "## Overall (test split, vs automatic labels)", "",
             f"- n = {len(test)}", f"- accuracy = {acc:.3f}", f"- macro F1 = {f1:.3f}", f"- Cohen's kappa = {kap:.3f}",
             f"- accuracy on non-ambiguous faces = {accuracy_score(clear['season'], clear['pred']):.3f} (n={len(clear)})",
             "", "![confusion](confusion_test.png)", ""]

    lines += ["## Breakdowns", "",
              "A big gap between groups means the model (or the labels) work worse for that group.", ""]
    for col, title in [("skin_tone_ITA", "Skin tone (ITA category)"), ("race", "Race (UTKFace label)"),
                       ("age_group", "Age group"), ("gender", "Gender"),
                       ("exposure", "Photo exposure"), ("color_cast", "Photo color cast")]:
        t = group_table(test, col)
        t.to_csv(out / f"by_{col}.csv", index=False)
        bar_chart(t, col, f"Accuracy by {title}", out / f"by_{col}.png")
        lines += [f"### {title}", "", md(t), "", f"![{col}](by_{col}.png)", ""]

    # season mix per skin tone: does everyone dark end up Autumn/Winter?
    mix = pd.crosstab(test["skin_tone_ITA"], test["pred"], normalize="index").reindex(columns=classes).fillna(0)
    lines += ["### Predicted season mix by skin tone", "",
              "Shows whether some skin tones can only ever get one or two seasons.", "",
              md(mix.reset_index()), ""]

    # lighting stress test
    n = min(a.stress_n, len(test))
    idx = np.random.default_rng(0).choice(len(test), n, replace=False)
    base_pred = test["pred"].to_numpy()[idx]
    base_rule = test["season"].to_numpy()[idx]
    rows = []
    for name, fn in PERTURB.items():
        pert = [np.clip(fn(imgs[i].astype(np.float32)), 0, 255).astype(np.uint8) for i in idx]
        p = np.array([classes[k] for k in predict_arrays(model, tf, pert, device).argmax(1)])
        meas = [measure_skin(im, white_balance=wb) for im in pert]
        r = season_from_values([m["L"] for m in meas], [m["hue"] for m in meas], ckpt["L_thresh"], ckpt["hue_thresh"])
        rows.append({"perturbation": name, "model_flip_rate": float((p != base_pred).mean()),
                     "pixel_rule_flip_rate": float((r != base_rule).mean())})
    stress = pd.DataFrame(rows)
    stress.to_csv(out / "lighting_stress.csv", index=False)
    lines += ["## Lighting stress test", "",
              f"Same {n} test faces, re-lit. A person's season doesn't change with the lamp, "
              "so every flip is an error. Lower is better.", "", md(stress), ""]

    # agreement with hand labels
    hp = Path(a.hand)
    if hp.exists():
        h = pd.read_csv(hp)
        h = h[h["hand_season"].isin(classes)].merge(df[["path", "split", "season"]], on="path")
        h_eval = h[h["split"] != "train"]
        note = "val+test images only"
        if len(h_eval) < 30:
            h_eval, note = h, "ALL hand-labeled images (some were in training; slightly optimistic)"
        if len(h_eval):
            hp_probs = predict_arrays(model, tf, [load_rgb(p) for p in h_eval["path"]], device)
            h_eval = h_eval.assign(pred=[classes[i] for i in hp_probs.argmax(1)])
            lines += ["## Agreement with your hand labels", "", f"Using {note}, n = {len(h_eval)}.", "",
                      f"- model vs you: {accuracy_score(h_eval['hand_season'], h_eval['pred']):.3f}",
                      f"- pixel rule vs you: {accuracy_score(h_eval['hand_season'], h_eval['season']):.3f}",
                      "", "This is the closest thing to the model's real-world accuracy.", ""]
            _common.plot_confusion(confusion_matrix(h_eval["hand_season"], h_eval["pred"], labels=classes),
                                   classes, "Model vs your labels", out / "confusion_hand.png")
            lines += ["![hand](confusion_hand.png)", ""]

    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines[:12]))
    print(stress.to_string(index=False))
    print(f"\nFull report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
