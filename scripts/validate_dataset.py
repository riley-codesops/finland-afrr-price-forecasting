from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finland_afrr_price_forecasting.dataset import load_market_rows
from finland_afrr_price_forecasting.validation import build_validation_summary


def main() -> None:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT_ROOT.parent.parent / ".downloads" / "finland_afrr_energy_market" / "extended_data_v2.csv"
    rows = load_market_rows(csv_path)
    summary = build_validation_summary(rows)

    artifact_path = PROJECT_ROOT / "artifacts" / "validation_summary.json"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
