"""
Fast scenario sampler that loads .lz4 scenario files produced by convert_scenarios.py.

Files are named scenario_{idx}.lz4 (0-indexed) and the sampler only needs
the prefix folder and total count — no CSV index file required.

Scenario files contain:
  - Pre-padded collision states
  - Pre-cached reset observation
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

# AgentInternalIndex layout
_AI_DIM = 8


@dataclass
class FastScenarioData:
    """Lightweight container holding all pre-processed scenario data as numpy arrays."""

    map_int: int
    ego_states: np.ndarray  # (N, 7) float64
    dt_per_iter: np.ndarray  # (N,)   float64
    route_roadblock_ids: np.ndarray  # (R,)   int64

    # Pre-extracted tracked objects (per-iteration ragged lists)
    pre_dynamic: List[np.ndarray] = field(default_factory=list)
    pre_static: List[np.ndarray] = field(default_factory=list)

    # Raw int arrays for direct use (no enum/object overhead)
    pre_dynamic_types_int: List[np.ndarray] = field(default_factory=list)
    pre_static_types_int: List[np.ndarray] = field(default_factory=list)
    tl_states_per_iter: List[np.ndarray] = field(default_factory=list)
    tl_connectors_per_iter: List[np.ndarray] = field(default_factory=list)

    # Collision data — pre-padded (N, max_coll, 5)
    coll_states_padded: np.ndarray = field(default_factory=lambda: np.zeros((0, 1, 5), dtype=np.float64))
    coll_counts: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))

    # Pre-cached reset observation
    reset_obs: Optional[Dict[str, np.ndarray]] = None


def _split_flat(flat_arr: np.ndarray, counts: np.ndarray, empty: np.ndarray) -> list:
    """Split a flat (N, D) array into per-iteration list using counts."""
    result = []
    offset = 0
    for c_raw in counts:
        c = int(c_raw)
        if c == 0:
            result.append(empty)
        else:
            result.append(flat_arr[offset : offset + c])
        offset += c
    return result


def load_fast_scenario_lz4(path: str) -> FastScenarioData:
    """Load an optimized .lz4 scenario file."""
    import lz4.frame

    with open(path, "rb") as f:
        raw = f.read()
    pack = pickle.loads(lz4.frame.decompress(raw))

    route_ids = pack["route_roadblock_ids"].astype(np.int64, copy=False)

    empty_dyn = np.zeros((0, _AI_DIM), dtype=np.float64)
    empty_stat = np.zeros((0, 5), dtype=np.float64)

    dyn_counts = pack["dyn_counts"]
    pre_dyn = _split_flat(pack["dyn_states"], dyn_counts, empty_dyn)
    dyn_types_flat = pack["dyn_types"]

    stat_counts = pack["stat_counts"]
    pre_stat = _split_flat(pack["stat_states"], stat_counts, empty_stat)
    stat_types_flat = pack["stat_types"]

    pre_dyn_types_int = _split_flat(
        dyn_types_flat.reshape(-1, 1).astype(np.int32), dyn_counts, np.zeros((0, 1), dtype=np.int32)
    )
    pre_dyn_types_int = [a.ravel() for a in pre_dyn_types_int]
    pre_stat_types_int = _split_flat(
        stat_types_flat.reshape(-1, 1).astype(np.int32), stat_counts, np.zeros((0, 1), dtype=np.int32)
    )
    pre_stat_types_int = [a.ravel() for a in pre_stat_types_int]

    tl_counts = pack["tl_counts"]
    tl_states_raw = pack["tl_states"].astype(np.int32)
    tl_connectors_raw = pack["tl_connectors"].astype(np.int32)
    tl_states_per_iter = _split_flat(tl_states_raw.reshape(-1, 1), tl_counts, np.zeros((0, 1), dtype=np.int32))
    tl_states_per_iter = [a.ravel() for a in tl_states_per_iter]
    tl_connectors_per_iter = _split_flat(tl_connectors_raw.reshape(-1, 1), tl_counts, np.zeros((0, 1), dtype=np.int32))
    tl_connectors_per_iter = [a.ravel() for a in tl_connectors_per_iter]

    return FastScenarioData(
        map_int=int(pack["map_int"]),
        ego_states=pack["ego_states"],
        dt_per_iter=pack["dt_per_iter"],
        route_roadblock_ids=route_ids,
        pre_dynamic=pre_dyn,
        pre_static=pre_stat,
        pre_dynamic_types_int=pre_dyn_types_int,
        pre_static_types_int=pre_stat_types_int,
        tl_states_per_iter=tl_states_per_iter,
        tl_connectors_per_iter=tl_connectors_per_iter,
        coll_states_padded=pack["coll_padded"],
        coll_counts=pack["coll_counts"],
        reset_obs=pack.get("reset_obs"),
    )


class FastScenarioSampler:
    """Sampler that reads scenario_{idx}.lz4 files produced by convert_scenarios.py.

    Parameters:
      - prefix: folder containing scenario_0.lz4 ... scenario_{n_scenarios-1}.lz4
      - n_scenarios: total number of scenarios
      - local_cache_folder: optional node-local folder; files are copied here on first
        access and subsequent loads are served from local storage.
    """

    def __init__(
        self,
        prefix: str,
        n_scenarios: int,
        local_cache_folder: str | None = None,
        do_cache: bool = True,
    ) -> None:
        self.prefix = prefix.rstrip("/")
        self.n_scenarios = n_scenarios
        self.local_cache_folder = local_cache_folder
        self.do_cache = do_cache and local_cache_folder is not None
        self._rng: Optional[np.random.Generator] = None
        self._rng_seed: object = object()

        if self.do_cache:
            os.makedirs(self.local_cache_folder, exist_ok=True)

    def sample(self, seed: Optional[int] = None) -> FastScenarioData:
        if self._rng is None or seed != self._rng_seed:
            self._rng = np.random.default_rng(seed=seed)
            self._rng_seed = seed

        idx = int(self._rng.integers(0, self.n_scenarios))
        return self._load(idx)

    def _load(self, idx: int) -> FastScenarioData:
        filename = f"scenario_{idx}.lz4"
        source_path = f"{self.prefix}/{filename}"

        if self.do_cache:
            local_path = os.path.join(self.local_cache_folder, filename)
            if os.path.exists(local_path):
                return self._load_file(local_path)

        fdata = self._load_file(source_path)

        if self.do_cache:
            self._cache_file(source_path, local_path)

        return fdata

    @staticmethod
    def _load_file(path: str) -> FastScenarioData:
        return load_fast_scenario_lz4(path)

    def _cache_file(self, source_path: str, local_path: str) -> None:
        """Copy the .lz4 file from source to local cache (atomic)."""
        import shutil
        import tempfile

        try:
            fd, tmp_path = tempfile.mkstemp(
                dir=self.local_cache_folder,
                suffix=".lz4",
            )
            os.close(fd)
            shutil.copy2(source_path, tmp_path)
            os.rename(tmp_path, local_path)
        except Exception:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
