import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *
cls, files, y = list_images(DATA / "crops")
for v in (0, 1):
    X = extract_features(files, f"inat_old_partial{v}", BACKBONE, "partial", seed=100 + v)
    print(v, X.shape, flush=True)
