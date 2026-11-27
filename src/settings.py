"""Input and output locations for the analysis."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("SDM_CHARLS", ROOT / "data" / "charls")).resolve()
RESULTS = Path(os.environ.get("SDM_RESULTS", ROOT / "results")).resolve()
WPP = ROOT / "data" / "wpp2024"
WORK = RESULTS / "work"
FIG = RESULTS / "figures"
FIG_S = RESULTS / "supplementary_figures"
SDD = RESULTS / "source_data"
TAB_MAIN = RESULTS / "tables"
TAB_S = RESULTS / "supplementary_tables"
