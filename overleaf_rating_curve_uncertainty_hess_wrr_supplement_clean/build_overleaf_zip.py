from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
ZIP_PATH = ROOT.with_suffix(".zip")

EXCLUDED_SUFFIXES = {
    ".aux",
    ".bbl",
    ".blg",
    ".fls",
    ".fdb_latexmk",
    ".log",
    ".out",
    ".synctex.gz",
    ".toc",
    ".csv",
    ".npz",
    ".gpkg",
    ".zip",
    ".pt",
    ".pth",
    ".pkl",
}
EXCLUDED_DIRS = {"__pycache__", "data", "runs", "checkpoints", "target_cache"}

def excluded(path: Path) -> bool:
    rel_parts = set(path.relative_to(ROOT).parts)
    if rel_parts & EXCLUDED_DIRS:
        return True
    name = path.name
    if name == ZIP_PATH.name:
        return True
    if path.relative_to(ROOT).as_posix() == "figures/figure_index.csv":
        return False
    return any(name.endswith(suffix) for suffix in EXCLUDED_SUFFIXES)

with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and not excluded(path):
            zf.write(path, path.relative_to(ROOT))

print(f"Wrote {ZIP_PATH}")
