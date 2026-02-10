"""
Process loghub raw log files and generate labeled CSV using rule-based labeling.

Reads raw logs from data/loghub/<DatasetName>/ and outputs data/loghub_labeled.csv
with columns: message, category, source

Run from project root: python scripts/process_loghub.py
"""

from pathlib import Path
import pandas as pd

RULE_KEYWORDS = {
    "auth": ["auth", "permission denied", "unauthorized", "login failed", "token", "access denied", "authentication failure"],
    "timeout": ["timeout", "timed out"],
    "config": ["config", "configuration", "environment variable", "invalid value", "missing", "configure", "keyword"],
    "bug": ["exception", "error", "null", "assert", "fatal", "panic", "segmentation", "failed", "forbidden", "does not exist"],
    "dependency": ["connection refused", "503", "502", "unavailable", "could not connect", "no route", "bind failed", "address already in use"],
    "rate-limit": ["rate limit", "429", "throttl", "quota exceeded"],
}


def rule_based_category(line: str) -> str | None:
    line_lower = line.lower()
    matches = []
    for cat, keywords in RULE_KEYWORDS.items():
        if any(kw in line_lower for kw in keywords):
            matches.append(cat)
    return matches[0] if len(matches) == 1 else None

ROOT = Path(__file__).resolve().parent.parent
LOGHUB_DIR = ROOT / "data" / "loghub"
OUTPUT_CSV = ROOT / "data" / "loghub_labeled.csv"


def read_log_file(log_path: Path) -> list[str]:
    """Read log file, return list of log lines (non-empty)."""
    lines = []
    try:
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if line:
                    lines.append(line)
    except Exception as e:
        print(f"Warning: Could not read {log_path}: {e}")
    return lines


def process_loghub_logs() -> pd.DataFrame:
    """Process all loghub datasets and return DataFrame with labeled messages."""
    all_data = []
    
    if not LOGHUB_DIR.exists():
        print(f"Loghub directory not found: {LOGHUB_DIR}")
        return pd.DataFrame(columns=["message", "category", "source"])
    
    for dataset_dir in LOGHUB_DIR.iterdir():
        if not dataset_dir.is_dir():
            continue
        
        dataset_name = dataset_dir.name
        log_files = list(dataset_dir.glob("*.log")) + list(dataset_dir.glob("*.txt"))
        
        if not log_files:
            print(f"No .log or .txt files found in {dataset_dir}")
            continue
        
        for log_file in log_files:
            print(f"Processing {dataset_name}/{log_file.name}...")
            lines = read_log_file(log_file)
            labeled_count = 0
            
            for line in lines:
                category = rule_based_category(line)
                if category:
                    all_data.append({
                        "message": line,
                        "category": category,
                        "source": f"{dataset_name}/{log_file.name}",
                    })
                    labeled_count += 1
            
            print(f"  Labeled {labeled_count}/{len(lines)} lines")
    
    return pd.DataFrame(all_data)


def main():
    """Process loghub logs and save labeled CSV."""
    print("Processing loghub datasets with rule-based labeling...\n")
    df = process_loghub_logs()
    
    if df.empty:
        print("\nNo labeled data generated. Check that loghub files exist in data/loghub/")
        return
    
    print(f"\nGenerated {len(df)} labeled messages")
    print("\nCategory distribution:")
    print(df["category"].value_counts())
    
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved to: {OUTPUT_CSV}")
    print("data_loader.load_labeled_logs() will merge this with labeled_logs.csv automatically.")


if __name__ == "__main__":
    main()
