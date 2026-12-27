"""Portable, standard-library file helpers for a standalone reproduction package.

Importing this module performs no file or network operations. It does not start
jobs or load executable objects. The caller chooses which computations to run.
"""
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path, PurePosixPath
import re
from tempfile import NamedTemporaryFile
from time import sleep


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def record(path, value):
    """Write JSON atomically in an existing directory. Preserve insertion order."""
    path = Path(path)
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    tmp = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False,
                                dir=path.parent, prefix=".json-") as f:
            tmp = Path(f.name)
            f.write(text)
        # A Windows reader can briefly prevent atomic replacement of a
        # progress file. Retry only the rename of the already written bytes.
        for retry in range(9):
            try:
                tmp.replace(path)
                break
            except OSError as error:
                if retry == 8 or getattr(error, "winerror", None) not in (5, 32, 33):
                    raise
                sleep(.05 * 2**retry)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _member(root, rel, leaf=False):
    """Reject absolute, noncanonical and linked paths in portable inventories."""
    if not isinstance(rel, str) or not rel:
        raise ValueError("missing relative name")
    names = PurePosixPath(rel).parts
    if (not names or (leaf and len(names) != 1) or "/".join(names) != rel
            or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", x)
                   or x.endswith(".") for x in names)):
        raise ValueError("invalid inventory member")
    root = Path(root).resolve()
    p = root.joinpath(*names)
    if p.resolve() != p or not p.is_relative_to(root):
        raise ValueError("inventory path is redirected")
    return p


def _verify(path, expected):
    if not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError("expected a lowercase SHA-256 digest")
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"digest mismatch or missing file: {path.name}")


def package_root(anchor=None):
    """The portable layout places this file in src/ and the catalog in config/."""
    root = (Path(anchor).resolve() if anchor is not None
            else Path(__file__).resolve().parents[1])
    catalog = load(_member(root, "config/inputs.json"))
    if catalog.get("format") != "planning-inputs-v1" or not catalog.get("assets"):
        raise ValueError("expected the standalone input catalog")
    return root


def verify_inputs(root, groups):
    """Check selected data against the catalog shipped with the software.

    Each asset has group, path (relative to data/), size and sha256 fields.
    The optional url field is documentation. No request is made here.
    """
    root = package_root(root)
    catalog = load(_member(root, "config/inputs.json"))
    wanted = set(groups)
    if not wanted:
        raise ValueError("specify at least one input group")
    data = _member(root, "data")
    found, files = set(), {}
    for a in catalog["assets"]:
        group = a["group"]
        if group not in wanted:
            continue
        name = a["path"]
        path = _member(data, name)
        if name in files or not path.is_file() or path.stat().st_size != a["size"]:
            raise ValueError(f"duplicate, absent or truncated input: {name}")
        _verify(path, a["sha256"])
        files[name] = a["sha256"]
        found.add(group)
    if found != wanted:
        raise ValueError("unknown or empty input group")
    return files


def artifact(root, name):
    """Locate a named output folder, without creating or replacing one."""
    return _member(_member(package_root(root), "artifacts"), name, leaf=True)


def new_artifact(root, name):
    folder = artifact(root, name)
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def complete_artifact(root, name, inputs):
    """Bind a new local index to the verified inputs used to produce it."""
    folder = artifact(root, name)
    index = _member(folder, "index.json")
    if not index.is_file() or not inputs or (folder/"inventory.json").exists():
        raise ValueError("missing input digests or index, or inventory already exists")
    info = {"format": "planning-artifact-v1", "name": name,
            "inputs": inputs, "index_sha256": digest(index)}
    record(folder/"inventory.json", info)
    return info


def verify_bank(root, name, tasks, inputs):
    """Check the local index, ordered tasks, model manifests and every array.

    File hashes establish local consistency. They do not establish that a
    machine reproduced a particular published numerical result.
    """
    folder = artifact(root, name)
    info = load(_member(folder, "inventory.json"))
    if (info["format"] != "planning-artifact-v1" or info["name"] != name
            or not inputs or info["inputs"] != inputs):
        raise ValueError("model inventory does not match requested inputs")
    index_file = _member(folder, "index.json")
    _verify(index_file, info["index_sha256"])
    index = load(index_file)
    if not index or tuple(index) != tuple(tasks):
        raise ValueError("missing, unexpected or reordered tasks")
    for task, expected in index.items():
        directory = _member(folder, task, leaf=True)
        manifest = _member(directory, "bank.json")
        _verify(manifest, expected)
        meta = load(manifest)
        files, parts = meta["sha256"], meta["parts"]
        if (meta["summary"]["task"] != task or "instances.npz" not in files
                or not parts or len(set(parts)) != len(parts)
                or not set(parts).issubset(files)
                or set(files) != {p.name for p in directory.glob("*.npz")}):
            raise ValueError(f"inconsistent array inventory for {task}")
        for filename, sha256 in files.items():
            _verify(_member(directory, filename, leaf=True), sha256)
    return index
