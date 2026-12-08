"""Create .env with random secrets (if missing) and render config/s3.json from it.

Usage: python3 scripts/init_env.py
Uses only the standard library so it can run before the virtual environment exists.
"""
import json
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV, EXAMPLE, S3_CONFIG = ROOT / ".env", ROOT / ".env.example", ROOT / "config" / "s3.json"
GENERATED = {"S3_ACCESS_KEY": lambda: "rag" + secrets.token_hex(8),
             "S3_SECRET_KEY": lambda: secrets.token_urlsafe(32),
             "POSTGRES_PASSWORD": lambda: secrets.token_urlsafe(24)}


def parse(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


if not ENV.exists():
    lines = []
    for line in EXAMPLE.read_text().splitlines():
        key = line.split("=", 1)[0].strip()
        if key in GENERATED and line.strip().endswith("change-me"):
            line = f"{key}={GENERATED[key]()}"
        lines.append(line)
    ENV.write_text("\n".join(lines) + "\n")
    ENV.chmod(0o600)
    print(f"created {ENV.name} with random secrets")

env = parse(ENV)
bad = [k for k in GENERATED if env.get(k, "change-me") == "change-me"]
if bad:
    raise SystemExit(f".env still has placeholder values for: {', '.join(bad)}")

S3_CONFIG.parent.mkdir(exist_ok=True)
S3_CONFIG.write_text(json.dumps({"identities": [{
    "name": "local-admin",
    "credentials": [{"accessKey": env["S3_ACCESS_KEY"], "secretKey": env["S3_SECRET_KEY"]}],
    "actions": ["Admin", "Read", "Write", "List", "Tagging"],
}]}, indent=2) + "\n")
S3_CONFIG.chmod(0o600)
print(f"wrote {S3_CONFIG.relative_to(ROOT)} from .env")
