"""Collects the numbers shown on the results page from artifacts/ into site/data.json.

python site/build_data.py           writes the file
python site/build_data.py --check   fails if the file or the README is out of date
"""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
OUTPUT = ROOT / "site" / "data.json"
PORTFOLIOS = ["long_short_net", "long_only_net", "ew_buy_hold"]


def rows(name):
    with open(ARTIFACTS / f"{name}.csv", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def growth(period):
    """Value of 1 invested, after costs, at the end of every 5-day holding period."""
    selected = [row for row in rows("backtest_periods") if row["period"] == period]
    curves = {}
    for name in PORTFOLIOS:
        value, curve = 1.0, []
        for row in selected:
            value *= 1 + float(row[name])
            curve.append(round(value, 4))
        curves[name] = curve
    return {"start": selected[0]["entry"][:10], "dates": [row["exit"][:10] for row in selected], "curves": curves}


def collect():
    run = {row[""]: row["value"] for row in rows("run_info")}
    final = run["final_model"]
    return {
        "finalModel": final,
        "test": [
            {"model": row["model"], "rmse": float(row["RMSE"]), "r2": float(row["R2"]), "direction": float(row["DirAcc"]) if row["DirAcc"] else None}
            for row in rows("test_metrics")
        ],
        "testRows": int(rows("test_metrics")[0]["n"]),
        "ranking": [
            *({"year": row["fold"], "ic": float(row["IC_mean"]), "test": False} for row in rows("walkforward_folds") if row["model"] == final),
            *({"year": row["year"], "ic": float(row[final]), "test": True} for row in rows("test_ic_by_year")),
        ],
        "deciles": [float(row["mean"]) for row in rows("test_deciles")],
        "backtest": {period: growth(period) for period in ("validation", "test")},
        "summary": [
            {"portfolio": row[""], "period": row["period"], "total": float(row["total_return"]), "drawdown": float(row["max_drawdown"])}
            for row in rows("backtest_summary")
            if row[""] in PORTFOLIOS
        ],
    }


def check(data):
    problems = []
    if json.loads(OUTPUT.read_text(encoding="utf-8")) != data:
        problems.append("site/data.json does not match artifacts/. Run: python site/build_data.py")
    for entry in data["summary"]:
        last = data["backtest"][entry["period"]]["curves"][entry["portfolio"]][-1]
        if abs(last - 1 - entry["total"]) > 0.001:
            problems.append(f"The {entry['period']} curve of {entry['portfolio']} does not end at its total return")
    readme = (ROOT / "README.md").read_text(encoding="utf-8").replace("**", "").replace(" (final)", "")
    for table, skipped in {"test_metrics": ["fit_s"], "validation_metrics": ["fit_s"], "backtest_summary": []}.items():
        for row in rows(table):
            line = "| " + " | ".join(value or "n/a" for key, value in row.items() if key not in skipped) + " |"
            if line not in readme:
                problems.append(f"README.md does not contain this row of {table}.csv: {line}")
    return problems


if __name__ == "__main__":
    collected = collect()
    if "--check" in sys.argv:
        found = check(collected)
        sys.exit("\n".join(found) if found else 0)
    OUTPUT.write_text(json.dumps(collected, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
