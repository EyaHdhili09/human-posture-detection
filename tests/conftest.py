import sys
from pathlib import Path

# Permet "from analysis..." quand on lance pytest depuis la racine du dépôt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
