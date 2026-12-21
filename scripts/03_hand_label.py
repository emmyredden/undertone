"""Goal 2a: hand-label a small, race-balanced sample. You never see the auto label.

Opens a window. Keys:
    1 Spring (warm, light)    2 Summer (cool, light)
    3 Autumn (warm, deep)     4 Winter (cool, deep)
    s skip (bad photo / can't tell)    b back    q quit (progress is saved)

    python scripts/03_hand_label.py --n 200

Tips: label in a room with neutral lighting, screen brightness fixed, and judge
warm vs cool and light vs deep separately before pressing the season key.
"""
import argparse
from pathlib import Path

import _common  # noqa: F401
import matplotlib.pyplot as plt
import pandas as pd

from undertone.data import stratified_sample
from undertone.skin import load_rgb

KEYS = {"1": "Spring", "2": "Summer", "3": "Autumn", "4": "Winter", "s": "skip"}


def build_queue(labels_csv, out_csv, n, seed):
    df = pd.read_csv(labels_csv)
    done = set(pd.read_csv(out_csv)["path"]) if Path(out_csv).exists() else set()
    df = df[~df["path"].isin(done)]
    per = -(-n // max(1, df["race"].fillna("Unknown").nunique()))
    q = stratified_sample(df, "race", per, seed)
    return q.sample(frac=1, random_state=seed)["path"].tolist()[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labels.csv")
    ap.add_argument("--out", default="data/hand_labels.csv")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    queue = build_queue(a.labels, a.out, a.n, a.seed)
    if not queue:
        print("Nothing left to label.")
        return
    existing = pd.read_csv(a.out) if Path(a.out).exists() else pd.DataFrame(columns=["path", "hand_season"])
    new = {}
    state = {"i": 0}

    fig, ax = plt.subplots(figsize=(5, 5.6))

    def save():
        rows = pd.DataFrame({"path": list(new), "hand_season": list(new.values())})
        pd.concat([existing, rows]).drop_duplicates("path", keep="last").to_csv(a.out, index=False)

    def show():
        ax.clear()
        ax.axis("off")
        if state["i"] >= len(queue):
            ax.set_title("Done! Close the window.")
            fig.canvas.draw_idle()
            return
        p = queue[state["i"]]
        ax.imshow(load_rgb(p))
        ax.set_title(f"{state['i'] + 1}/{len(queue)}   current: {new.get(p, '-')}\n"
                     "1 Spring  2 Summer  3 Autumn  4 Winter  s skip  b back  q quit", fontsize=9)
        fig.canvas.draw_idle()

    def on_key(ev):
        if ev.key in KEYS and state["i"] < len(queue):
            new[queue[state["i"]]] = KEYS[ev.key]
            save()
            state["i"] += 1
        elif ev.key == "b":
            state["i"] = max(0, state["i"] - 1)
        elif ev.key == "q":
            save()
            plt.close(fig)
            return
        show()

    fig.canvas.mpl_connect("key_press_event", on_key)
    show()
    plt.show()
    print(f"Labeled {len(new)} images this session -> {a.out}")


if __name__ == "__main__":
    main()
