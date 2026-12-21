"""Shared constants for the Undertone project."""

SEASONS = ["Spring", "Summer", "Autumn", "Winter"]

# Classic 4-season model = two axes:
#   undertone (warm vs cool)  x  depth (light vs deep)
SEASON_AXES = {
    "Spring": ("warm", "light"),
    "Summer": ("cool", "light"),
    "Autumn": ("warm", "deep"),
    "Winter": ("cool", "deep"),
}
AXES_TO_SEASON = {v: k for k, v in SEASON_AXES.items()}

# UTKFace filename: [age]_[gender]_[race]_[datetime].jpg
RACES = {0: "White", 1: "Black", 2: "Asian", 3: "Indian", 4: "Others"}
GENDERS = {0: "Male", 1: "Female"}
AGE_BINS = [0, 13, 20, 40, 60, 200]
AGE_LABELS = ["0-12", "13-19", "20-39", "40-59", "60+"]

# Skin sampling regions as fractions (x0, y0, x1, y1) of an aligned UTKFace
# crop (200x200). Run scripts/00_preview_regions.py to check them on real
# images and tweak if the boxes land on hair, eyes or background.
SKIN_REGIONS = {
    "left_cheek": (0.22, 0.50, 0.38, 0.65),
    "right_cheek": (0.62, 0.50, 0.78, 0.65),
    "forehead": (0.38, 0.16, 0.62, 0.27),
}

# What the final function hands back. Hex colors are starting points; edit freely.
PALETTES = {
    "Spring": {
        "description": "Warm and light: clear, fresh, golden colors.",
        "colors": {"coral": "#FF7F61", "peach": "#FFB38A", "golden yellow": "#F6C445",
                   "warm turquoise": "#2EC4B6", "ivory": "#FFF8E7", "light camel": "#D8B384"},
        "avoid": ["black", "icy pastels", "dusty grays"],
        "metals": ["yellow gold", "rose gold"],
    },
    "Summer": {
        "description": "Cool and light: soft, muted, blue-based colors.",
        "colors": {"lavender": "#B8A9D9", "powder blue": "#A7C7E7", "rose pink": "#E8A0B4",
                   "soft gray": "#A9A9B3", "mauve": "#B784A7", "soft navy": "#3F4F75"},
        "avoid": ["orange", "mustard", "harsh black"],
        "metals": ["silver", "white gold", "platinum"],
    },
    "Autumn": {
        "description": "Warm and deep: rich, earthy, muted colors.",
        "colors": {"rust": "#B7410E", "olive": "#708238", "mustard": "#D4A017",
                   "camel": "#C19A6B", "deep teal": "#22577A", "chocolate": "#5C3A21"},
        "avoid": ["icy pastels", "fuchsia", "stark white"],
        "metals": ["yellow gold", "bronze", "copper"],
    },
    "Winter": {
        "description": "Cool and deep: high-contrast, saturated, jewel colors.",
        "colors": {"true black": "#111111", "pure white": "#FFFFFF", "royal blue": "#2240A8",
                   "emerald": "#0B8457", "fuchsia": "#C2185B", "icy gray": "#DDE3EA"},
        "avoid": ["orange", "camel", "muted earth tones"],
        "metals": ["silver", "platinum", "white gold"],
    },
}
