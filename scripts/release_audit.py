"""Verify the source bundle before using any downloaded or generated files."""
import hashlib
import json
from pathlib import Path
import re


def audit(root):
    root = Path(root).resolve()
    manifest = root/"config"/"sha256.json"
    if manifest.is_symlink() or manifest.resolve() != manifest:
        raise ValueError("redirected checksum list")
    listed = json.loads(manifest.read_text(encoding="utf8"))
    required = {"README.md", "requirements.txt", "reproduce.py", "SECURITY.md",
                "THIRD_PARTY.md", "config/inputs.json", "scripts/smoke.py",
                "src/public_runtime.py", "src/model_bank.py", "src/pair_check.py",
                "src/main_check.py", "src/neural_bank.py", "src/transfer.py", "src/bridge.py",
                "src/composite.py", "src/nearby.py", "src/anchor_distance.py",
                "src/rank_screen.py", "src/passive_all.py", "src/margin_design.py",
                "scripts/screen_contract.py","scripts/quantization_check.py"}
    if not required.issubset(listed):
        raise ValueError("incomplete public file inventory")
    found = set()
    for p in root.iterdir():
        if p.name in ("data", "artifacts", ".git", ".venv"):
            continue
        for f in ([p] if not p.is_dir() else p.rglob("*")):
            if f.is_symlink() or f.resolve() != f:
                raise ValueError("redirected package member")
            if f.is_file() and f != manifest:
                rel = f.relative_to(root).as_posix()
                if f.stat().st_size > 2*2**20:
                    raise ValueError("unexpected large member")
                raw = f.read_bytes()
                text = raw.decode("utf8")
                if listed.get(rel) != hashlib.sha256(raw).hexdigest():
                    raise ValueError("modified or unexpected member: "+rel)
                if f.suffix == ".py":
                    compile(text, rel, "exec")
                if rel != "scripts/release_audit.py":
                    scan(rel+"\n"+text)
                found.add(rel)
    if found != set(listed):
        raise ValueError("missing source members")
    assets = json.loads((root/"config"/"inputs.json").read_text(encoding="utf8"))["assets"]
    if (len(assets) != 12 or len({a["path"] for a in assets}) != 12
            or any(not re.fullmatch("[0-9a-f]{64}", a["sha256"]) or a["size"] <= 0 for a in assets)):
        raise ValueError("incomplete input fingerprints")
    print("Verified", len(found), "source and documentation files and 12 input fingerprints.")


def scan(text):
    patterns = (
        r"(?i)\b(?:api[_-]?key|password|auth(?:orization)?|access[_-]?token|cookie)\s*[:=]\s*\S+",
        r"(?i)BEGIN [A-Z ]*PRIVATE KEY|gh[pousr]_[0-9A-Za-z]{20,}|AKIA[A-Z0-9]{16}",
        r"(?i)\b(?:ssh[-_ ]?host|proxyjump|session[_-]?token)\b",
        r"(?i)(?:\b[A-Z]:[\\/]|/(?:home|users|mnt|srv|opt)/[\w.-]+/)",
        r"(?i)(?:submitted\s+to|under\s+review\s+at|target\s+(?:journal|venue)|reviewer\s+response)",
        r"(?i)(?:current[_]decision|latest[_]hand[o]ff|project[_]state|experiment[_]execution|work[_]order)",
        r"(?i)^[^\n]*(?:\.env|\.pem|\.p12|\.key|\.pt|\.ckpt|\.pth|\.pkl|\.safetensors)\n",
        r"(?i)https?://[^/\s]+@|https?://(?:localhost|(?:[0-9]+\.){3}[0-9]+)",
    )
    for i, pattern in enumerate(patterns):
        if re.search(pattern, text):
            raise ValueError("source check "+str(i)+" failed in "+text.splitlines()[0])


if __name__ == "__main__":
    audit(Path(__file__).resolve().parents[1])
