"""Draw manuscript Figures 3–5 from the three accompanying editable CSV files."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def text_colour(rgba):
    # Relative luminance of the rounded 8-bit sRGB background at the cell centre.
    rgb = np.round(np.array(rgba[:3]) * 255) / 255
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    luminance = linear @ [0.2126, 0.7152, 0.0722]
    black = (luminance + 0.05) / 0.05
    white = 1.05 / (luminance + 0.05)
    return ("black", black) if black >= white else ("white", white)


def annotate(ax, values, mesh, fmt, size, figure, panel, audit):
    for (row, col), value in np.ndenumerate(values):
        ink, contrast = text_colour(mesh.cmap(mesh.norm(value)))
        assert contrast >= 4.5
        label = format(value, fmt)
        ax.text(col, row, label, ha="center", va="center", color=ink, fontsize=size)
        audit.append((figure, panel, row, col, label, ink, contrast))


def save(fig, dest, stem):
    for ext in ("svg", "pdf", "png", "tiff"):
        options = {"dpi":330} if ext == "png" else {}
        if ext == "tiff":
            options = {"dpi":600, "pil_kwargs":{"compression":"tiff_lzw"}}
        fig.savefig(dest / (stem + "." + ext), **options)
    plt.close(fig)


def figure3(source, dest, audit):
    selection = rows(source / "Fig3_fresh_selection_data.csv")
    assert len(selection) == 64
    keyed = {(r["panel"], r["language_or_dpi"], int(r["scale_or_psm"]), int(r["psm_or_value"])):
             float(r["exact_fields_or_cells_percent"]) for r in selection}
    assert len(keyed) == 64
    psms = (3, 4, 6, 11)
    panels = (("region_tesseract","eng","Region, English"), ("region_tesseract","tur","Region, Turkish"),
              ("region_tesseract","eng+tur","Region, both"), ("fullpage_fields","tur","Full page, Turkish"))
    fig, axes = plt.subplots(1, 4, figsize=(6.8, 1.99), layout="constrained")
    for i, (ax, (kind, lang, title)) in enumerate(zip(axes, panels)):
        scale = (150,200,300,400) if i == 3 else (1,2,3,4)
        matrix = np.array([[keyed[kind,lang,s,p] for p in psms] for s in scale])
        mesh = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=15, aspect="auto", interpolation="nearest")
        annotate(ax, matrix, mesh, ".1f", 8, 3, title, audit)
        ax.set(xticks=range(4), xticklabels=psms, yticks=range(4), xlabel="PSM")
        ax.set_yticklabels([str(s) if i == 3 else f"×{s}" for s in scale])
        ax.set_title(title, fontsize=8.8)
        if i == 0: ax.set_ylabel("Enlargement")
        if i == 3: ax.set_ylabel("DPI")
        ax.tick_params(length=0, pad=2)
        for spine in ax.spines.values(): spine.set_visible(False)
    save(fig, dest, "Fig3_fresh_selection")


def figure4(source, dest, audit):
    fields = rows(source / "fresh_exact_fields_figure4.csv")
    names = {"rapid1":"RapidOCR ORT 1.2.3","rapid3":"RapidOCR 3.10.0","easy":"EasyOCR 1.7.2",
             "docling_tuned":"Docling 2.150.1","tesseract_selected":"Tesseract region",
             "tesseract_fullpage_selected":"Tesseract full page"}
    assert {r["route"] for r in fields} == set(names)
    cols = [k for k in fields[0] if k != "route"]
    matrix = np.array([[int(r[k]) for k in cols] for r in fields])
    assert matrix.shape == (6,15) and np.all((0 <= matrix) & (matrix <= 40))
    cmap = LinearSegmentedColormap.from_list("blue", ["#f7f9fc","#b9d8e3","#5791aa","#205676","#14354d"])
    fig, ax = plt.subplots(figsize=(6.8, 2.68), layout="constrained")
    mesh = ax.imshow(matrix, vmin=0, vmax=40, cmap=cmap, aspect="auto", interpolation="nearest")
    annotate(ax, matrix, mesh, "d", 8.0, 4, "held-out fields", audit)
    ax.set(xticks=range(len(cols)),xticklabels=cols,yticks=range(len(fields)),yticklabels=[names[r["route"]] for r in fields])
    ax.tick_params(length=0, pad=3)
    plt.setp(ax.get_xticklabels(), rotation=49, ha="right", rotation_mode="anchor")
    for spine in ax.spines.values(): spine.set_visible(False)
    save(fig, dest, "Fig4_fresh_fields")


def figure5(source, dest):
    scores = rows(source / "Fig5_fresh_supplementary_data.csv")
    assert len(scores) == 34 and all(int(r["n_reports"]) == 40 for r in scores)
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 2.96), layout="constrained",
                                      gridspec_kw={"width_ratios":[1.05,1.35]})
    ablations = [r for r in scores if r["panel"] == "tesseract_ablation"]
    short = {"English":"English","Turkish":"Turkish","Eng+Tur":"Both","grey":"Grey","fixed160":"Fixed 160",
             "otsu":"Otsu","sauvola":"Sauvola","niblack":"Niblack","gridremoval":"Grid removal","whitelist":"Whitelist*"}
    def measures(data):
        values = np.array([float(r["fields_exact_mean"]) for r in data])
        errors = [values - [float(r["ci95_low"]) for r in data], [float(r["ci95_high"]) for r in data] - values]
        assert np.all(np.asarray(errors) >= 0)
        return values, errors
    values, errors = measures(ablations)
    left.bar(np.arange(10), values, color="#507a99", width=.72)
    left.errorbar(np.arange(10), values, yerr=errors, fmt="none", ecolor="#161616", capsize=2, lw=.8)
    left.set_xticks(range(10), [short[r["condition"]] for r in ablations], rotation=52, ha="right")
    left.set_ylabel("Exact fields (of 15)")
    left.set_title("Tesseract ablations", fontsize=9.5)
    conditions = ("clean","blur","combined","down50","down67","jpeg20","jpeg50","noise")
    styles = (("Tesseract","#424242","o","-"),("RapidOCR 1.2.3","#9a4a05","s","--"),
              ("RapidOCR 3.10.0","#145e92","^","-."))
    for model, colour, marker, line in styles:
        indexed = {r["condition"]:r for r in scores if r["panel"] == "robustness" and r["model"] == model}
        assert set(indexed) == set(conditions)
        values, errors = measures([indexed[c] for c in conditions])
        right.errorbar(range(8), values, yerr=errors, color=colour, marker=marker, linestyle=line,
                       markersize=3.7, capsize=2, lw=1, label=model)
    right.set_xticks(range(8), ["Clean","Blur","Combined","50% size","67% size","JPEG 20","JPEG 50","Noise"], rotation=45, ha="right")
    right.set_title("Header degradation",fontsize=9.5)
    right.legend(loc="lower right", fontsize=7.1, frameon=True, edgecolor="none", framealpha=.95)
    for ax in (left,right):
        ax.set_ylim(0,15)
        ax.set_yticks([0,5,10,15])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d2d2d2", lw=.55)
        ax.tick_params(axis="x", pad=1.5, length=2)
    save(fig, dest, "Fig5_fresh_supplementary")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--output-dir", type=Path, default=Path.cwd())
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.3,"svg.fonttype":"none","pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False,"text.color":"#14202b","axes.labelcolor":"#14202b"})
    audit = []
    figure3(args.data_dir, args.output_dir, audit)
    figure4(args.data_dir, args.output_dir, audit)
    figure5(args.data_dir, args.output_dir)
    with (args.output_dir / "figure_label_contrast_checks.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer=csv.writer(stream)
        writer.writerow(["figure","panel","row_zero_based","column_zero_based","label","ink","sRGB_contrast_ratio"])
        writer.writerows(audit)
    print(f"Three figures generated. {len(audit)} numerical labels checked. Minimum contrast {min(v[-1] for v in audit):.3f}.")


if __name__ == "__main__":
    main()
