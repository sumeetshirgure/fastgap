"""E1 configurations (experiments.md §1.2) and circuit generation."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass

from experiments.common.provenance import EXTERN, RAW

CULTIV = EXTERN / "magic-state-cultivation"
CIRCUITS = RAW / "msc" / "circuits"
END2END = "end2end-inplace-distillation"
ESCAPE = "escape-to-big-matchable-code"


@dataclass(frozen=True)
class Config:
    id: str
    circuit_type: str
    d1: int
    d2: int
    p: float
    chunk_shots: int  # shots sampled per chunk, giving about 50k kept shots
    seed: int  # chunk c uses seed * 10**6 + c
    r2: int = 5

    @property
    def r1(self) -> int:
        return self.d1

    @property
    def published(self) -> bool:
        """Whether stats.csv has this circuit with the desaturation decoder."""
        return self.circuit_type == END2END

    def circuit_path(self):
        out = CIRCUITS / self.id
        found = sorted(out.glob("*.stim"))
        if not found:
            subprocess.run(
                [sys.executable, str(CULTIV / "tools" / "make_circuits"), "--circuit_type", self.circuit_type,
                 "--noise_strength", str(self.p), "--basis", "Y", "--gateset", "css", "--out_dir", str(out),
                 "--d1", str(self.d1), "--d2", str(self.d2), "--r1", "d1", "--r2", str(self.r2)],
                check=True)
            found = sorted(out.glob("*.stim"))
        assert len(found) == 1, found
        return found[0]


# make_circuits raises NotImplementedError for end-to-end circuits with d1 = 7, so C7 uses the
# escape-only circuit, the fallback of §1.2. Its attempts exclude injection and cultivation.
CONFIGS = {c.id: c for c in [
    Config("C3-1e-3", END2END, 3, 15, 1e-3, 100_000, 31),
    Config("C5-1e-3", END2END, 5, 15, 1e-3, 1_000_000, 51),
    Config("C5-5e-4", END2END, 5, 15, 5e-4, 220_000, 52),
    Config("C7esc-5e-4", ESCAPE, 7, 17, 5e-4, 200_000, 71),
]}

HEADLINE = ("grafted_corners", 32)
ABLATION = [("boundary_only", 0)] + [
    (s, k) for s in ("faces_corners", "fps", "grafted", "greedy_cover", "grafted_corners") for k in (8, 16, 32)
]
