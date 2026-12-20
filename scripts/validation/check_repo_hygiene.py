"""Check git-tracked files for prohibited artifacts without scanning ignored local files."""

import fnmatch
import subprocess
import sys

ALLOWED_EXACT = {
    ".env.example",
    "research/datasets/manifest.example.json",
    "frontend/package-lock.json",
    "intelligence/requirements-phase1.lock.txt",
    "intelligence/requirements-phase2.lock.txt",
}

PROHIBITED_PATTERNS = [
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.db",
    "*.sqlite",
    "*.sqlite3",
    "*.pdf",
    "*.gguf",
    "*.bin",
    "*.safetensors",
    "*.pt",
    "*.pth",
    "*.onnx",
    "*.faiss",
    "*.index",
    ".venv/*",
    "*/.venv/*",
    "venv/*",
    "*/venv/*",
    "node_modules/*",
    "*/node_modules/*",
    "frontend/.next/*",
    "research/datasets/*.csv",
    "research/datasets/*.json",
    "research/datasets/*.parquet",
    "research/results/*.csv",
    "research/results/*.json",
    "research/results/*.png",
    "*.tmp",
    "*.log",
    "docker-compose*.yml",
    "Dockerfile*",
]


def is_allowed(path: str) -> bool:
    if path in ALLOWED_EXACT:
        return True
    if path.endswith("/.gitkeep") or path == ".gitkeep":
        return True
    return path.startswith("tests/fixtures/") and path.endswith(".pdf")


def main() -> int:
    result = subprocess.run(
        ["git", "ls-files"],
        check=True,
        capture_output=True,
        text=True,
    )
    tracked_files = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    violations: list[str] = []

    for path in tracked_files:
        if is_allowed(path):
            continue
        for pattern in PROHIBITED_PATTERNS:
            if fnmatch.fnmatch(path, pattern):
                violations.append(f"{path} (matched '{pattern}')")
                break

    if violations:
        print("Prohibited tracked artifacts detected:", file=sys.stderr)
        for item in violations:
            print(f"  - {item}", file=sys.stderr)
        return 1

    print(f"Repository safety check passed ({len(tracked_files)} tracked files inspected).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
