import yaml
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt


def extract_slice(img, slice_idx, n_cols, row):
    w, h = img.size
    col_w = w // n_cols
    row_h = h // 2

    left = slice_idx * col_w
    upper = row * row_h
    right = left + col_w
    lower = upper + row_h

    return img.crop((left, upper, right, lower))


def main(cfg_path):
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    rows = cfg["rows"]
    cols = cfg["columns"]
    slice_idx = cfg["slice_index"]
    n_cols_img = cfg["n_cols_per_image"]

    n_rows = len(rows)
    n_cols = len(cols)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3 * n_cols, 3 * n_rows),
        squeeze=False
    )

    # ---- draw images ----
    for i, row_cfg in enumerate(rows):
        for j, col_cfg in enumerate(cols):
            ax = axes[i][j]

            # set column titles
            if i == 0:
                ax.set_title(col_cfg["label"], fontsize=12)

            img_path = row_cfg.get(col_cfg["key"])

            if img_path is None:
                ax.text(
                    0.5, 0.5, "N/A",
                    ha="center", va="center",
                    fontsize=11,
                    color="gray",
                    alpha=0.6
                )
                ax.axis("off")
                continue

            img = Image.open(img_path).convert("L")
            crop_row = 0 if col_cfg["key"] == "gt" else 1

            tile = extract_slice(
                img,
                slice_idx=slice_idx,
                n_cols=n_cols_img,
                row=crop_row
            )

            ax.imshow(tile, cmap="gray")
            ax.axis("off")

    # label alignment
    fig.canvas.draw()

    for i, row_cfg in enumerate(rows):
        ax = axes[i][0]
        bbox = ax.get_position()
        y_center = bbox.y0 + bbox.height / 2

        fig.text(
            bbox.x0 - 0.04,
            y_center,
            row_cfg["name"],
            rotation=90,
            va="center",
            ha="center",
            fontsize=12
        )

    plt.subplots_adjust(left=0.15, wspace=0.05, hspace=0.08)

    out_path = Path(cfg["output"]["path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(
        out_path,
        dpi=cfg["output"]["dpi"],
        bbox_inches="tight",
        pad_inches=0.02
    )
    plt.close()

    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python 3Dvolume.py src/utils/figures/3Dvolume.yaml")
        exit(1)
    main(sys.argv[1])
