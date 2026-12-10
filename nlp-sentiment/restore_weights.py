"""Reassemble and verify the trained BERT-tiny checkpoint from GitHub."""
import hashlib
from pathlib import Path
import tempfile

MODEL_DIR = Path(__file__).resolve().parent / "results" / "model"
EXPECTED_SHA256 = "9c606d6faeea7e08060867805b7b8d37b8502f27f1882adb7297666f176a0173"


def restore():
    destination = MODEL_DIR / "model.safetensors"
    if destination.exists():
        if hashlib.sha256(destination.read_bytes()).hexdigest() != EXPECTED_SHA256:
            raise SystemExit("Existing weights differ from the published checkpoint.")
        print(f"Verified {destination.name}")
        return
    parts = sorted((MODEL_DIR / "parts").glob("*.part"))
    if len(parts) != 30:
        raise SystemExit("Expected 30 checkpoint parts. Check that the repository was cloned in full.")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=MODEL_DIR, delete=False) as handle:
            temporary = Path(handle.name)
            digest = hashlib.sha256()
            for part in parts:
                data = part.read_bytes()
                digest.update(data)
                handle.write(data)
        if digest.hexdigest() != EXPECTED_SHA256:
            raise SystemExit("Checkpoint checksum mismatch.")
        temporary.replace(destination)
        print(f"Restored {destination.name}")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    restore()
