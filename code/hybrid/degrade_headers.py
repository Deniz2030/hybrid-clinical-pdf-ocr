"""Controlled degradations of the header image.

  python r2_degrade.py <data_v2> <out_folder>

For every test report the embedded header image is degraded in seven ways and written as an image file
(<out>/images/<degradation>/Hxx.png or .jpg). For the first ten test reports and four degradations a PDF is also
written in which only the embedded image is replaced (<out>/pdf/Hxx_<degradation>.pdf); these are used for Docling.
"""
import sys, os, io, json, glob
import numpy as np, pymupdf
from PIL import Image, ImageFilter

DATA, OUT = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(2026)


def noise(im, sd):
    a = np.asarray(im, dtype=np.float32) + rng.normal(0, sd, (im.height, im.width, 3) if im.mode == "RGB" else (im.height, im.width))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def down(im, f): return im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS)


def jpeg(im, q):
    b = io.BytesIO(); im.save(b, "JPEG", quality=q); b.seek(0); return Image.open(b), b.getvalue()


DEG = {  # name: function(image) -> (image, jpeg bytes or None)
    "jpeg50": lambda im: jpeg(im, 50),
    "jpeg20": lambda im: jpeg(im, 20),
    "down67": lambda im: (down(im, 2 / 3), None),
    "down50": lambda im: (down(im, 0.5), None),
    "blur": lambda im: (im.filter(ImageFilter.GaussianBlur(1.0)), None),
    "noise": lambda im: (noise(im, 12), None),
    "combined": lambda im: jpeg(noise(down(im, 2 / 3).filter(ImageFilter.GaussianBlur(0.7)), 8), 40),
}
PDF_DEG = ("jpeg20", "down50", "blur", "combined")

refs = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(DATA, "H*.json")))]
test = [r for r in refs if r["split"] == "test"]
for name in DEG: os.makedirs(os.path.join(OUT, "images", name), exist_ok=True)
os.makedirs(os.path.join(OUT, "pdf"), exist_ok=True)
for k, r in enumerate(test):
    src = Image.open(os.path.join(DATA, r["id"] + "_header.png")).convert("RGB")
    for name, f in DEG.items():
        im, jb = f(src)
        path = os.path.join(OUT, "images", name, r["id"] + (".jpg" if jb else ".png"))
        open(path, "wb").write(jb) if jb else im.save(path)
        if k < 10 and name in PDF_DEG:
            d = pymupdf.open(os.path.join(DATA, r["id"] + ".pdf")); xref = d[0].get_images(full=True)[0][0]
            if jb is None:
                b = io.BytesIO(); im.convert("RGB").save(b, "PNG"); data = b.getvalue()
            else: data = jb
            d[0].replace_image(xref, stream=data)
            d.save(os.path.join(OUT, "pdf", f"{r['id']}_{name}.pdf"), garbage=3, deflate=True)
print("degraded", len(test), "reports;", len(glob.glob(os.path.join(OUT, "pdf", "*.pdf"))), "PDFs")
