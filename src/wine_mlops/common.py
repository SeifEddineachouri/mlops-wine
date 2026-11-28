import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

ID = "sample_id"
TARGET = "target"
CLASSES = [0, 1, 2]
FEATURES = [
    "alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium",
    "total_phenols", "flavanoids", "nonflavanoid_phenols", "proanthocyanins",
    "color_intensity", "hue", "od280/od315_of_diluted_wines", "proline",
]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                            delete=False) as temporary:
        temporary.write(content)
        temporary_path = Path(temporary.name)
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_params(root):
    with (Path(root) / "params.yaml").open(encoding="utf-8-sig") as stream:
        return yaml.safe_load(stream)


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_sha256(root):
    root = Path(root)
    source_paths = sorted((root / "src" / "wine_mlops").glob("*.py"))
    digest = hashlib.sha256()
    for path in [*source_paths, root / "params.yaml", root / "requirements.txt"]:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def git_commit(root):
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                                text=True, capture_output=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unversioned"
    return result.stdout.strip()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def environment_text():
    frozen = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze", "--exclude-editable"], text=True,
    )
    return f"Python {platform.python_version()}\n{platform.platform()}\n\n{frozen}"
