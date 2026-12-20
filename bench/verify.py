"""Check the published files and replay the audit with stock Python 3.11+."""
import hashlib
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
manifest = root / 'evidence/confirm91/SHA256SUMS.txt'
records = manifest.read_text(encoding='utf-8').splitlines()
for line in records:
    expected, name = line.split('  ', 1)
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise SystemExit('Invalid manifest path')
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise SystemExit(f'SHA-256 mismatch: {name}')
print(f'SHA-256 OK ({len(records)} files)', flush=True)
sys.exit(subprocess.call([sys.executable, '-B', '-X', 'utf8', 'bench/audit.py',
                          'evidence/confirm91', 'strict'], cwd=root))
