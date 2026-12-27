"""Fetch or verify the fixed benchmark inputs. No network access on import."""
from hashlib import sha256
from urllib.request import Request, urlopen
from time import sleep

from public_runtime import _member, load, package_root, record, verify_inputs

ROADS = ("Barcelona", "Winnipeg", "Chicago-Sketch", "chicago-regional")
POWER = ("NP", "DE", "FR", "BE")


def retrieve(item):
    urls = [item["url"]]
    if item["group"] in POWER:
        urls.append("https://zenodo.org/records/4624805/files/"+item["group"]+".csv?download=1")
    for retry in range(3):
        try:
            url = urls[retry % len(urls)]
            if not url.startswith(("https://raw.githubusercontent.com/bstabler/TransportationNetworks/",
                                   "https://zenodo.org/api/records/4624805/files/",
                                   "https://zenodo.org/records/4624805/files/")):
                raise ValueError("unexpected public data source")
            req = Request(url, headers={"User-Agent": "planning-reproduction/1"})
            with urlopen(req, timeout=90) as response:
                raw = response.read(item["size"]+1)
            if len(raw) != item["size"] or sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError("download failed the fixed size or SHA-256 check")
            return raw
        except (OSError, ValueError):
            if retry == 2:
                raise
            sleep(2+retry)


def prepare(root, energy_only=False, download=False):
    root = package_root(root)
    groups = POWER if energy_only else ROADS+POWER
    assets = load(root/"config"/"inputs.json")["assets"]
    items = [a for a in assets if a["group"] in groups]
    if len(items) != (4 if energy_only else 12):
        raise ValueError("unexpected catalog size")
    data = _member(root, "data")
    for item in items:
        dest = _member(data, item["path"])
        if download and not dest.exists():
            print("Fetching", item["path"], flush=True)
            content = retrieve(item)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as f:
                f.write(content)
    observed = verify_inputs(root, groups)
    if not energy_only:
        roads = [a for a in items if a["group"] in ROADS]
        for group in ROADS:
            for kind in ("net", "flow"):
                choices = list((data/group).glob("*_"+kind+".tntp"))
                if len(choices) != 1 or choices[0].relative_to(data).as_posix() not in observed:
                    raise ValueError("unexpected network file selection")
        record(_member(data, "manifest.json"),
               [{"path": a["path"], "sha256": a["sha256"]} for a in roads])
    record(_member(data, "EPF/manifest.json"),
           [{"name": a["group"]+".csv", "sha256": a["sha256"]}
            for a in items if a["group"] in POWER])
    return observed
