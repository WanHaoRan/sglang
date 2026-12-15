"""result.json in this folder, updated in place as each driver finishes a piece (a reboot loses nothing written)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "result.json")


def load() -> dict:
    if os.path.exists(PATH):
        with open(PATH) as fh:
            return json.load(fh)
    return {}


def update(section: str, value, key: str | None = None) -> None:
    d = load()
    if key is None:
        d[section] = value
    else:
        d.setdefault(section, {})[key] = value
    tmp = PATH + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(d, fh, indent=1, default=float)
    os.replace(tmp, PATH)


def rnd(x, nd=3):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: rnd(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v, nd) for v in x]
    return x
