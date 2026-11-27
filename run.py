"""Run the CHARLS depression policy analysis."""
import argparse
import os
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root / "data" / "charls")
    parser.add_argument("--output-dir", type=Path, default=root / "results")
    parser.add_argument("--reuse-fits", action="store_true",
                        help="Reuse trusted CTMC fits for the same input data in the output directory.")
    args = parser.parse_args()
    data, output = args.data_dir.resolve(), args.output_dir.resolve()
    for source in (data, root / "data", root / "src"):
        if source == output or source in output.parents or output in source.parents:
            parser.error("Choose an output directory separate from the input data and source code.")
    os.environ["SDM_CHARLS"] = str(data)
    os.environ["SDM_RESULTS"] = str(output)
    sys.path.insert(0, str(root / "src"))
    from lib_panel import ITEMS, build_panel
    from settings import WORK, FIG, FIG_S, SDD, TAB_MAIN, TAB_S, WPP

    required = [path for path, _ in ITEMS.values() if path]
    required += ["CHARLS_harmonized/H_CHARLS_D_Data.dta",
                 "CHARLS2026/raw_dta/2023/Sample_Infor.dta", "CHARLS2026/raw_dta/2023/Weights.dta"]
    required += [f"CHARLS2020/raw_dta/{module}.dta" for module in
                 ("Sample_Infor", "Demographic_Background", "Weights")]
    required += [f"CHARLS2026/raw_dta/{year}/{module}.dta" for year in (2021, 2022, 2023)
                 for module in ("Cognition_Depression", "Demographics", "Health_Status_and_Functioning")]
    missing = [name for name in required if not (data / name).is_file()]
    missing += [f"wpp2024/china_{year}.csv" for year in range(2011, 2051)
                if not (WPP / f"china_{year}.csv").is_file()]
    if missing:
        parser.error("Missing inputs (see data/README.md):\n" + "\n".join(missing))
    for folder in (WORK, FIG, FIG_S, SDD, TAB_MAIN, TAB_S):
        folder.mkdir(parents=True, exist_ok=True)
    build_panel(force=True)
    import estimate
    import simulate
    estimate.main(force_ctmc=not args.reuse_fits)
    simulate.main()
    import tables
    import figures
    print(f"Analysis complete. Results in {output}")


if __name__ == "__main__":
    main()
