"""
Optional: download a small Loghub dataset and optionally append rule-based
pseudo-labels to data/labeled_logs.csv.

Loghub: https://github.com/logpai/loghub
Datasets are on Zenodo; this script only adds instructions or a minimal sample
so the main dataset stays curated. Run from project root.
"""

from pathlib import Path

LOGHUB_SMALL = {
    "Linux": "https://zenodo.org/records/8196385/files/Linux.tar.gz?download=1",
    "Apache": "https://zenodo.org/records/8196385/files/Apache.tar.gz?download=1",
}

RULE_KEYWORDS = {
    "auth": ["auth", "permission denied", "unauthorized", "login failed", "token", "access denied"],
    "timeout": ["timeout", "timed out"],
    "config": ["config", "configuration", "environment variable", "invalid value", "missing"],
    "bug": ["exception", "error", "null", "assert", "fatal", "panic", "segmentation"],
    "dependency": ["connection refused", "503", "502", "unavailable", "could not connect", "no route"],
    "rate-limit": ["rate limit", "429", "throttl", "quota exceeded"],
}


def rule_based_category(line: str) -> str | None:
    """
    Return a category if the line matches exactly one rule strongly, else None.
    Used for optional expansion; not used for primary curated data.
    """
    line_lower = line.lower()
    matches = []
    for cat, keywords in RULE_KEYWORDS.items():
        if any(kw in line_lower for kw in keywords):
            matches.append(cat)
    if len(matches) == 1:
        return matches[0]
    return None


def main() -> None:
    print("Loghub datasets (download manually if needed):")
    for name, url in LOGHUB_SMALL.items():
        print(f"  {name}: {url}")
    print()
    print("Rule-based pseudo-labeling is available via rule_based_category(line).")
    print("To expand data/labeled_logs.csv with loghub lines, parse the downloaded")
    print("log file and append (message, category) for lines where rule_based_category returns non-None.")


if __name__ == "__main__":
    main()
