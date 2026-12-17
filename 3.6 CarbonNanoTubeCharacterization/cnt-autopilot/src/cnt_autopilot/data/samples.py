"""Sample access with a hard integrity boundary.

A sample file (tem_cnt_data) is TOML whose *first line* is the reactor log (what a lab knows) and whose body is the
ground truth (for the microscope to read, not the agent). This module exposes:

* `Sample.reactor`   -> the parsed reactor log only (agent-visible),
* `Sample.specimen`  -> an opaque `SpecimenText` handed to the simulator, whose content the agent never parses,
* `load_truth(...)`  -> lives in `cnt_autopilot.evaluation.truth` and is the ONLY place the body is parsed.

Agent-runtime modules (simulator controller, vision, bayesian, active_learning, stopping) import only this file.
`tests/test_integrity.py` checks statically that none of them import the evaluation/truth code.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

REACTOR_KEYS = ("catalyst_nm", "temperature_C", "feed", "time_min")
_REACTOR_RE = re.compile(r"^#\s*reactor:\s*(.*)$")


def data_root() -> Path:
    """Folder of the tem_cnt_data checkout (env CNT_DATA overrides)."""
    env = os.environ.get("CNT_DATA")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[4] / "ext" / "tem_cnt_data"


@dataclass(frozen=True)
class Reactor:
    """Synthesis conditions from the reactor log (the only sample metadata an agent may read)."""

    catalyst_nm: float
    temperature_C: float
    feed: float
    time_min: float

    def as_dict(self) -> dict[str, float]:
        return {k: getattr(self, k) for k in REACTOR_KEYS}


class SpecimenText:
    """The sample file, sealed: the simulator needs it to build the specimen, the agent must not read it.

    `repr`/`str` never reveal the content; only `_for_simulator()` returns it (called by the TEM controller)."""

    __slots__ = ("_text", "name")

    def __init__(self, text: str, name: str):
        self._text, self.name = text, name

    def _for_simulator(self) -> str:
        return self._text

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"SpecimenText({self.name!r}, sealed)"

    __str__ = __repr__


def parse_reactor(first_line: str) -> Reactor:
    m = _REACTOR_RE.match(first_line.strip())
    if not m:
        raise ValueError(f"not a reactor log line: {first_line!r}")
    kv = dict(re.findall(r"(\w+)\s*=\s*([-+\d.eE]+)", m.group(1)))
    missing = [k for k in REACTOR_KEYS if k not in kv]
    if missing:
        raise ValueError(f"reactor log lacks {missing}: {first_line!r}")
    return Reactor(**{k: float(kv[k]) for k in REACTOR_KEYS})


@dataclass(frozen=True)
class Sample:
    split: str  # "train" | "eval" | "test"
    sid: str  # file stem, e.g. "S12"
    path: Path
    reactor: Reactor

    @property
    def scene_name(self) -> str:
        """The specimen's name in the microscope library (the file's `name` key is `<split>-<sid>`)."""
        return f"{self.split}-{self.sid}"

    @property
    def specimen(self) -> SpecimenText:
        return SpecimenText(self.path.read_text(encoding="utf-8"), self.scene_name)


def _key(p: Path) -> int:
    return int(p.stem[1:])


def list_samples(split: str, root: Path | None = None) -> list[Sample]:
    folder = (root or data_root()) / split
    if not folder.is_dir():
        raise FileNotFoundError(f"no split folder {folder}")
    out = []
    for p in sorted(folder.glob("*.toml"), key=_key):
        with p.open(encoding="utf-8") as fh:
            first = fh.readline()
        out.append(Sample(split, p.stem, p, parse_reactor(first)))
    return out


def get_sample(split: str, sid: str, root: Path | None = None) -> Sample:
    for s in list_samples(split, root):
        if s.sid == sid:
            return s
    raise KeyError(f"{split}/{sid}")
