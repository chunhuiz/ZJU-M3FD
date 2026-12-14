
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FOLDERS = (
    ROOT / "Multi-modal Fusion",
    ROOT / "Transfer learning",
    ROOT / "Fault Diagnosis",
    ROOT / "Anomaly Detection",
    ROOT,
)

def add_paths():
    for folder in FOLDERS:
        text = str(folder)
        if text in sys.path:
            sys.path.remove(text)
        sys.path.insert(0, text)

add_paths()
