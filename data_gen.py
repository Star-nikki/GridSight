"""GridSight step 1: synthetic satellite sequences with true building masks.

Output layout (file name = AAAA_D.png, AAAA = area number, D = date 1 to 6):

data/train/images/0001_1.png ... 3000 training images
data/train/masks/0001_1.png ... matching masks (same name)
data/test_A/images/ city test images, no masks here
data/test_B/images/ village test images, no masks here
data/truth/test_A/masks/ true masks, used only to score predictions
data/truth/test_B/masks/
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SIZE, DATES = 96, 6
OUT = Path("data")
SPLITS = {"train": ("A", 500), "test_A": ("A", 100), "test_B": ("B", 100)}

REGIONS = {
    "A": dict(ground=[(150, 140, 125), (135, 130, 120), (160, 150, 130), (120, 125, 110)],
              roofs=[(175, 175, 180), (200, 195, 185), (130, 130, 135), (165, 110, 95),
                     (110, 120, 140), (190, 170, 150)],
              count=(22, 34), side=(8, 16), gap=1, trees=(6, 14), patches=(0, 3),
              roads=(2, 5), road_w=(3, 6), road_base=(135, 135, 138), l_shape=0.4),
    "B": dict(ground=[(125, 135, 90), (110, 125, 80), (140, 140, 95), (130, 120, 85)],
              roofs=[(170, 80, 60), (90, 110, 160), (180, 150, 100), (120, 120, 125),
                     (150, 60, 50), (70, 130, 120)],
              count=(6, 12), side=(6, 12), gap=5, trees=(40, 80), patches=(5, 10),
              roads=(1, 3), road_w=(2, 4), road_base=(165, 145, 115), l_shape=0.2),
}


def jitter(rng, colour, amount=12):
    return tuple(int(np.clip(c + rng.integers(-amount, amount + 1), 0, 255)) for c in colour)


def make_ground(rng, cfg):
    base = np.array(jitter(rng, cfg["ground"][rng.integers(len(cfg["ground"]))]), np.float32)
    noise = rng.normal(0, 1, (SIZE // 8, SIZE // 8)).astype(np.float32)
    big = np.asarray(Image.fromarray(noise).resize((SIZE, SIZE), Image.BICUBIC))
    arr = base + big[..., None] * rng.uniform(4, 10) * np.array([1, 1, 0.8], np.float32)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    for _ in range(int(rng.integers(*cfg["patches"]))):
        x, y, r = rng.integers(0, SIZE), rng.integers(0, SIZE), rng.integers(5, 14)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=jitter(rng, (80, 115, 65), 15))
    return np.asarray(img.filter(ImageFilter.GaussianBlur(1.5)))


def make_roads(rng, cfg):
    roads = []
    for _ in range(int(rng.integers(*cfg["roads"]))):
        pick, width = rng.random(), int(rng.integers(*cfg["road_w"]))
        if pick < 0.4:
            y = int(rng.integers(8, SIZE - 8))
            pts = [(0, y), (SIZE, y)]
        elif pick < 0.8:
            x = int(rng.integers(8, SIZE - 8))
            pts = [(x, 0), (x, SIZE)]
        else:
            pts = [(0, int(rng.integers(0, SIZE))), (SIZE, int(rng.integers(0, SIZE)))]
        roads.append((pts, width, jitter(rng, cfg["road_base"], 10)))
    return roads


def make_scene(rng, region):
    """Fixed layout shared by all 6 dates."""
    cfg = REGIONS[region]
    roads = make_roads(rng, cfg)
    occ = Image.new("L", (SIZE, SIZE), 0)
    for pts, width, _ in roads:
        ImageDraw.Draw(occ).line(pts, fill=255, width=width + 1)
    used = np.asarray(occ) > 0

    buildings, target, gap = [], int(rng.integers(*cfg["count"])), cfg["gap"]
    for _ in range(4000):
        if len(buildings) == target:
            break
        w, h = (int(v) for v in rng.integers(*cfg["side"], size=2))
        x, y = int(rng.integers(1, SIZE - w - 1)), int(rng.integers(1, SIZE - h - 1))
        rects = [(x, y, x + w - 1, y + h - 1)]
        if rng.random() < cfg["l_shape"]: # L shape: add a wing
            w2, h2 = max(w // 2, 3), max(h // 2, 3)
            wx = x if rng.random() < 0.5 else x + w - w2
            rects.append((wx, y + h, wx + w2 - 1, y + h + h2 - 1))
        bx0, by0 = min(r[0] for r in rects), min(r[1] for r in rects)
        bx1, by1 = max(r[2] for r in rects), max(r[3] for r in rects)
        if bx1 >= SIZE - 1 or by1 >= SIZE - 1:
            continue
        if used[max(by0 - gap, 0):by1 + gap + 1, max(bx0 - gap, 0):bx1 + gap + 1].any():
            continue
        for r in rects:
            used[r[1]:r[3] + 1, r[0]:r[2] + 1] = True
        roof = cfg["roofs"][rng.integers(len(cfg["roofs"]))]
        main = rects[0]
        unit = None
        if w >= 6 and h >= 6 and rng.random() < 0.4: # rooftop unit
            unit = (main[0] + int(rng.integers(1, w - 3)), main[1] + int(rng.integers(1, h - 3)))
        buildings.append(dict(rects=rects, colour=jitter(rng, roof), start=0,
                              gable=bool(rng.random() < 0.4), unit=unit))

    # 1 to 3 new buildings, first seen on date 2 to 5 (index 1 to 4).
    n_new = min(int(rng.integers(1, 4)), max(len(buildings) - 2, 1))
    order = rng.permutation(len(buildings))
    for i in order[:n_new]:
        buildings[i]["start"] = int(rng.integers(1, DATES - 1))

    trees = []
    for _ in range(cfg["trees"][1] * 3):
        if len(trees) >= int(rng.integers(*cfg["trees"])):
            break
        x, y, r = int(rng.integers(0, SIZE)), int(rng.integers(0, SIZE)), int(rng.integers(1, 4))
        if not used[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1].any():
            trees.append((x, y, r, jitter(rng, (55, 100, 50), 15)))

    old = [i for i, b in enumerate(buildings) if b["start"] == 0]
    return dict(roads=roads, buildings=buildings, trees=trees, ground=make_ground(rng, cfg),
                sun0=rng.uniform(0, 2 * np.pi), old=old)


def render(rng, scene, t, occluded):
    """Draw one date. occluded = index of a building under heavy shadow on this date, or None."""
    img = Image.fromarray(scene["ground"])
    draw = ImageDraw.Draw(img)
    for pts, width, colour in scene["roads"]:
        draw.line(pts, fill=colour, width=width)

    visible = [b for b in scene["buildings"] if t >= b["start"]]

    # Sun direction and shadow length change with the date.
    angle = scene["sun0"] + np.deg2rad(25 * t + rng.uniform(-8, 8))
    length = rng.uniform(2, 7)
    dx, dy = length * np.cos(angle), length * np.sin(angle)
    shade = Image.new("L", (SIZE, SIZE), 0)
    sdraw = ImageDraw.Draw(shade)
    for b in visible:
        for x0, y0, x1, y1 in b["rects"]:
            for f in np.linspace(0, 1, 8):
                sdraw.rectangle((x0 + f * dx, y0 + f * dy, x1 + f * dx, y1 + f * dy), fill=120)
    img.paste((20, 20, 30), mask=shade)

    draw = ImageDraw.Draw(img)
    for x, y, r, colour in scene["trees"]:
        draw.ellipse((x - r, y - r, x + r, y + r), fill=colour)

    mask = np.zeros((SIZE, SIZE), np.uint8)
    for b in visible:
        dark = tuple(int(c * 0.75) for c in b["colour"])
        light = tuple(min(int(c * 1.12), 255) for c in b["colour"])
        for x0, y0, x1, y1 in b["rects"]:
            draw.rectangle((x0, y0, x1, y1), fill=b["colour"], outline=dark)
            mask[y0:y1 + 1, x0:x1 + 1] = 1
        x0, y0, x1, y1 = b["rects"][0]
        if b["gable"]:
            if x1 - x0 >= y1 - y0:
                draw.rectangle((x0 + 1, y0 + 1, (x0 + x1) // 2, y1 - 1), fill=light)
            else:
                draw.rectangle((x0 + 1, y0 + 1, x1 - 1, (y0 + y1) // 2), fill=light)
        if b["unit"]:
            ux, uy = b["unit"]
            draw.rectangle((ux, uy, ux + 1, uy + 1), fill=dark)

    arr = np.asarray(img, np.float32).copy()

    # Heavy shadow on one old building on this date. The mask stays 1.
    if occluded is not None:
        for x0, y0, x1, y1 in scene["buildings"][occluded]["rects"]:
            arr[max(y0 - 1, 0):y1 + 3, max(x0 - 1, 0):x1 + 3] *= 0.35

    arr *= rng.uniform(0.8, 1.15) * rng.uniform(0.95, 1.05, 3)
    arr += rng.normal(0, 5, arr.shape)
    return arr, mask


def add_cloud(rng, arr):
    cloud = Image.new("L", (SIZE, SIZE), 0)
    cdraw = ImageDraw.Draw(cloud)
    if rng.random() < 0.5:
        cdraw.rectangle((0, 0, SIZE, SIZE), fill=int(rng.integers(50, 100)))
    else:
        for _ in range(int(rng.integers(1, 4))):
            x, y, r = rng.integers(0, SIZE), rng.integers(0, SIZE), rng.integers(8, 22)
            cdraw.ellipse((x - r, y - r, x + r, y + r), fill=int(rng.integers(130, 210)))
        cloud = cloud.filter(ImageFilter.GaussianBlur(5))
    alpha = np.asarray(cloud, np.float32)[..., None] / 255
    return arr * (1 - alpha) + 235 * alpha


def make_split(region, n, seed):
    rng = np.random.default_rng(seed)
    images = np.zeros((n, DATES, SIZE, SIZE, 3), np.uint8)
    masks = np.zeros((n, DATES, SIZE, SIZE), np.uint8)
    for i in range(n):
        scene = make_scene(rng, region)
        forced = i == 0 # first area: visible, shadowed, clear (dates 1, 2, 3)
        occ_building, occ_date = None, -1
        if scene["old"] and (forced or rng.random() < 0.25):
            occ_building = int(scene["old"][rng.integers(len(scene["old"]))])
            occ_date = 1 if forced else int(rng.integers(1, DATES - 1))
        for t in range(DATES):
            arr, mask = render(rng, scene, t, occ_building if t == occ_date else None)
            if rng.random() < 0.3 and not (forced and t < 3):
                arr = add_cloud(rng, arr)
            images[i, t] = np.clip(arr, 0, 255).astype(np.uint8)
            masks[i, t] = mask
    return images, masks


def preview_variety(images, path):
    rows = 4
    fig, axes = plt.subplots(rows, DATES, figsize=(14, 2.4 * rows))
    for r in range(rows):
        for t in range(DATES):
            axes[r, t].imshow(images[r, t])
            axes[r, t].axis("off")
            if r == 0:
                axes[r, t].set_title(f"Date {t + 1}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def preview_pair(images, masks, path):
    fig, axes = plt.subplots(2, DATES, figsize=(14, 5))
    for t in range(DATES):
        axes[0, t].imshow(images[t])
        axes[0, t].set_title(f"Date {t + 1}")
        axes[1, t].imshow(masks[t], cmap="gray", vmin=0, vmax=1)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save(images, masks, image_dir, mask_dir):
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    for i in range(len(images)):
        for t in range(DATES):
            name = f"{i + 1:04d}_{t + 1}.png"
            Image.fromarray(images[i, t]).save(image_dir / name)
            Image.fromarray(masks[i, t] * 255).save(mask_dir / name)


def main():
    OUT.mkdir(exist_ok=True)
    for seed, (name, (region, n)) in enumerate(SPLITS.items()):
        images, masks = make_split(region, n, seed)
        # Buildings are never demolished, so a mask pixel must never go from 1 to 0.
        assert (np.diff(masks.astype(np.int8), axis=1) >= 0).all()
        mask_dir = OUT / name / "masks" if name == "train" else OUT / "truth" / name / "masks"
        save(images, masks, OUT / name / "images", mask_dir)
        print(f"{name}: {n * DATES} images, building pixels {masks.mean():.1%}")
        if name == "train":
            preview_variety(images, OUT / "preview_variety.png")
        else:
            preview_pair(images[0], masks[0], OUT / f"preview_{name}.png")


if __name__ == "__main__":
    main()