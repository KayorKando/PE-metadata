"""Build talks/2026-11-17/figs from the result figures (run from the repo root)."""
import shutil
from pathlib import Path
from PIL import Image

OUT = Path("talks/2026-11-17/figs")
OUT.mkdir(parents=True, exist_ok=True)
R17 = Path("figures/results-2026-11-17")

# Aug-PE vs MAPLE: keep the first 3 of 6 panels (blind JSD, other JSD, MAUVE)
im = Image.open("results/nano5-2026-11-16/augpe/eps4.0/drift_curves.png")
w, h = im.size
im.crop((0, 0, w // 2 + 5, h)).save(OUT / "augpe_curves.png")

# per-attribute rounds: legend + first row (the three blind attributes)
Image.open(R17 / "attr_rounds.png").crop((0, 75, 2183, 660)).save(OUT / "blind_rounds.png")

# ftt5_rounds: left panel (blind JSD) and the two MAUVE panels, without the legend row
im = Image.open(R17 / "ftt5_rounds.png")
im.crop((0, 130, 868, 721)).save(OUT / "ftt5_blind.png")
im.crop((872, 130, 2586, 721)).save(OUT / "ftt5_mauve.png")

for src in [R17 / "attr_start_end.png", R17 / "lenmatch_vs_n.png",
            Path("figures/ft-results-2026-11-16/drift_by_eps.png")]:
    shutil.copy(src, OUT / src.name)
