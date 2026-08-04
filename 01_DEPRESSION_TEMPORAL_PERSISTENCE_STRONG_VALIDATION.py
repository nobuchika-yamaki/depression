#!/usr/bin/env python3
"""
Strong, preregistration-style validation of short-timescale EEG temporal
persistence as a candidate depressive phenotype in OpenNeuro ds003478.

This is a raw-to-results pipeline.  It intentionally does not read, compare
against, or optimize itself against any previous preprocessing output.

Primary confirmatory design
--------------------------
1. Start from the original EEGLAB .set/.fdt files and BIDS events tables.
2. Apply the same group-blind preprocessing and run-level eligibility rules
   to every participant.
3. Learn bilateral alpha-envelope representation using only low-BDI run 1.
4. Freeze that representation.
5. Test the prespecified directional claim in the independent run 2:
   high BDI (>=13) has lower 200-ms persistence than low BDI (<7).
6. Report two-sided inference, internal run replication, dimensional and
   clinical validation, specificity, reliability, and robustness checks.

The script is a single-file analysis program intended for a local Mac.  It
creates numbered CSV outputs, figures, a machine-readable manifest, and a
Markdown report in a new output directory.

Example
-------
python3 01_DEPRESSION_TEMPORAL_PERSISTENCE_STRONG_VALIDATION.py \
  --bids-root ~/Desktop/ds003478 \
  --participants ~/Desktop/ds003478/participants.tsv \
  --output-root ~/Desktop/ds003478_temporal_persistence_strong_validation

Dependencies
------------
Python 3.10 or newer, numpy, pandas, scipy, mne>=1.10, scikit-learn,
matplotlib.
The script never installs packages automatically.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import datetime as dt
import hashlib
import json
import logging
import math
import os
import platform
import re
import shutil
import sys
import traceback
import warnings
from pathlib import Path
from typing import Any, Iterable, Sequence

# Prevent each process from starting a second pool of BLAS threads.
for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_var, "1")


SCRIPT_VERSION = "1.2.1"
COMPATIBLE_CACHE_SCRIPT_VERSIONS = ("1.1.0", "1.2.0")
RANDOM_SEED = 3478

# These are fixed before looking at any group result.
LOW_BDI_MAX = 6.0
HIGH_BDI_MIN = 13.0
INVALID_PARTICIPANT = "sub-038"  # explicitly labelled INVALID PARTICIPANT

PRIMARY_REPRESENTATION = "control_pca24_k3"
PRIMARY_CONDITION = "EC"
PRIMARY_BAND = "alpha"
PRIMARY_OUTCOME = "lag200"
PRIMARY_SESSION = "02"

BANDS: dict[str, tuple[float, float]] = {
    "theta": (4.0, 7.0),
    "alpha": (8.0, 12.0),
    "beta": (13.0, 30.0),
}

# A priori bilateral pairs.  Pairs lacking a valid standard position are
# omitted before seeing clinical data.  The cerebellar pair is deliberately
# not approximated if a standard montage lacks CB1/CB2 coordinates.
HOMOLOGOUS_PAIRS: tuple[tuple[str, str], ...] = (
    ("FP1", "FP2"),
    ("AF3", "AF4"),
    ("F7", "F8"),
    ("F5", "F6"),
    ("F3", "F4"),
    ("F1", "F2"),
    ("FT7", "FT8"),
    ("FC5", "FC6"),
    ("FC3", "FC4"),
    ("FC1", "FC2"),
    ("T7", "T8"),
    ("C5", "C6"),
    ("C3", "C4"),
    ("C1", "C2"),
    ("M1", "M2"),
    ("TP7", "TP8"),
    ("CP5", "CP6"),
    ("CP3", "CP4"),
    ("CP1", "CP2"),
    ("P7", "P8"),
    ("P5", "P6"),
    ("P3", "P4"),
    ("P1", "P2"),
    ("PO7", "PO8"),
    ("PO5", "PO6"),
    ("PO3", "PO4"),
    ("CB1", "CB2"),
    ("O1", "O2"),
)

AUXILIARY_TYPES = {
    "HEOG": "eog",
    "VEOG": "eog",
    "EOG": "eog",
    "EKG": "ecg",
    "ECG": "ecg",
}


@dataclasses.dataclass(frozen=True)
class Config:
    bids_root: str
    participants: str
    output_root: str
    n_jobs: int
    phase: str
    overwrite: bool
    skip_ica: bool
    max_subjects: int | None
    permutations: int
    window_sec: float = 20.0
    metric_edge_trim_sec: float = 1.0
    feature_sfreq: float = 10.0
    detector_sfreq: float = 100.0
    ica_sfreq: float = 100.0
    max_bad_fraction: float = 0.25
    min_positioned_eeg: int = 56
    min_pairs: int = 20
    min_primary_windows: int = 2
    max_ica_components: int = 30
    max_ica_exclude: int = 6
    pca_max_components: int = 5
    primary_pair_count: int = 24
    pca_samples_per_run: int = 2500

    def analysis_hash(self, script_version: str | None = None) -> str:
        payload = dataclasses.asdict(self).copy()
        for key in (
            "output_root",
            "n_jobs",
            "phase",
            "overwrite",
            "max_subjects",
            "permutations",
        ):
            payload.pop(key, None)
        payload["_script_version"] = script_version or SCRIPT_VERSION
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def compatible_analysis_hashes(self) -> set[str]:
        return {
            self.analysis_hash(),
            *(
                self.analysis_hash(script_version=version)
                for version in COMPATIBLE_CACHE_SCRIPT_VERSIONS
            ),
        }


def require_dependencies() -> dict[str, str]:
    from packaging.version import Version

    required = {
        "numpy": ("numpy>=1.24", "1.24"),
        "pandas": ("pandas>=2.0", "2.0"),
        "scipy": ("scipy>=1.10", "1.10"),
        "mne": ("mne>=1.10,<2", "1.10"),
        "sklearn": ("scikit-learn>=1.3", "1.3"),
        "matplotlib": ("matplotlib>=3.7", "3.7"),
    }
    versions: dict[str, str] = {}
    missing: list[str] = []
    for module_name, (package_name, minimum_version) in required.items():
        try:
            module = __import__(module_name)
            installed_version = str(getattr(module, "__version__", "unknown"))
            versions[module_name] = installed_version
            if (
                installed_version == "unknown"
                or Version(installed_version) < Version(minimum_version)
            ):
                missing.append(package_name)
        except Exception:
            missing.append(package_name)
    if missing:
        command = "python3 -m pip install --upgrade " + " ".join(
            f'"{item}"' for item in missing
        )
        raise SystemExit(
            "\nRequired scientific packages are missing.\n"
            "Install them once, then run this script again:\n\n"
            f"  {command}\n"
        )
    return versions


def setup_logging(output_root: Path) -> logging.Logger:
    output_root.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("temporal_persistence")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(
        output_root / "00_execution_log.txt", mode="a", encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(console)
    logger.addHandler(file_handler)
    return logger


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=json_default)
    temporary.replace(path)


def json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, tuple)):
        return list(value)
    raise TypeError(f"Cannot serialize {type(value)!r}")


def robust_z(values: Any) -> Any:
    import numpy as np

    values = np.asarray(values, dtype=float)
    median = np.nanmedian(values)
    mad = np.nanmedian(np.abs(values - median))
    if not np.isfinite(mad) or mad < np.finfo(float).eps:
        return np.zeros(values.shape, dtype=float)
    return 0.6744897501960817 * (values - median) / mad


def canonical_run(value: str | int | float) -> str:
    match = re.search(r"(\d+)", str(value))
    return f"{int(match.group(1)):02d}" if match else str(value)


def classify_condition(trial_type: Any, value: Any = None) -> str | None:
    text = str(trial_type).strip().lower()
    if "eyes closed" in text:
        return "EC"
    if "eyes open" in text:
        return "EO"
    value_text = str(value).strip()
    if value_text in {"1", "3", "5", "11", "13", "15"}:
        return "EC"
    if value_text in {"2", "4", "6", "12", "14", "16"}:
        return "EO"
    return None


def parse_event_blocks(events_path: Path, raw_duration: float) -> list[dict[str, Any]]:
    import pandas as pd

    events = pd.read_csv(events_path, sep="\t")
    if "onset" not in events.columns:
        raise ValueError(f"No onset column in {events_path}")
    if "trial_type" not in events.columns and "value" not in events.columns:
        raise ValueError(f"No condition label column in {events_path}")
    trial = events.get("trial_type", pd.Series(index=events.index, dtype=object))
    value = events.get("value", pd.Series(index=events.index, dtype=object))
    events = events.assign(
        _condition=[
            classify_condition(t, v) for t, v in zip(trial.tolist(), value.tolist())
        ]
    )
    events["onset"] = pd.to_numeric(events["onset"], errors="coerce")
    events = events.loc[events["onset"].notna()].sort_values("onset").reset_index(drop=True)
    blocks: list[dict[str, Any]] = []
    active_condition: str | None = None
    active_start: float | None = None
    active_source_row: int | None = None

    for row_index, row in events.iterrows():
        condition = row["_condition"]
        # pandas may materialize Python None as floating NaN during iterrows,
        # depending on the pandas version and the other column dtypes.
        if condition is None or pd.isna(condition):
            continue
        condition = str(condition).upper()
        if condition not in {"EC", "EO"}:
            continue
        onset = max(0.0, float(row["onset"]))
        if active_condition is None:
            active_condition = condition
            active_start = onset
            active_source_row = int(row_index)
        elif condition != active_condition:
            if active_start is not None and onset > active_start:
                blocks.append(
                    {
                        "condition": active_condition,
                        "start": active_start,
                        "end": min(onset, raw_duration),
                        "source_row": active_source_row,
                    }
                )
            active_condition = condition
            active_start = onset
            active_source_row = int(row_index)

    if active_condition is not None and active_start is not None:
        end = raw_duration
        later = events.loc[events["onset"] > active_start]
        if "trial_type" in later.columns:
            finish = later.loc[
                later["trial_type"]
                .astype(str)
                .str.contains("Start and Finish", case=False, na=False)
            ]
            if not finish.empty:
                end = min(end, float(finish.iloc[-1]["onset"]))
        if end > active_start:
            blocks.append(
                {
                    "condition": active_condition,
                    "start": active_start,
                    "end": end,
                    "source_row": active_source_row,
                }
            )

    # Remove implausibly short fragments without using clinical information.
    return [b for b in blocks if b["end"] - b["start"] >= 5.0]


def make_windows(
    blocks: Sequence[dict[str, Any]], window_sec: float, raw_duration: float
) -> list[dict[str, Any]]:
    windows: list[dict[str, Any]] = []
    per_condition: dict[str, int] = {"EC": 0, "EO": 0}
    for block_index, block in enumerate(blocks):
        duration = max(0.0, float(block["end"]) - float(block["start"]))
        count = int(math.floor((duration + 1e-8) / window_sec))
        for within_block in range(count):
            start = float(block["start"]) + within_block * window_sec
            end = start + window_sec
            if end > float(block["end"]) + 1e-6 or end > raw_duration + 1e-6:
                continue
            condition = str(block["condition"]).upper()
            if condition not in per_condition:
                continue
            window_id = per_condition[condition]
            per_condition[condition] += 1
            windows.append(
                {
                    "condition": condition,
                    "window_id": window_id,
                    "block_index": block_index,
                    "start": start,
                    "end": end,
                }
            )
    return windows


def load_participants(path: Path) -> Any:
    import numpy as np
    import pandas as pd

    participants = pd.read_csv(path, sep="\t")
    required = {"participant_id", "sex", "age", "BDI", "STAI", "SCID"}
    missing = sorted(required.difference(participants.columns))
    if missing:
        raise ValueError(f"participants.tsv is missing columns: {missing}")
    participants = participants.copy()
    participants["participant_id"] = participants["participant_id"].astype(str)
    for column in ("sex", "age", "BDI", "STAI", "HamD"):
        if column in participants.columns:
            participants[column] = pd.to_numeric(participants[column], errors="coerce")
    participants["invalid_record"] = (
        participants["participant_id"].eq(INVALID_PARTICIPANT)
        | participants.get("SCID_notes", pd.Series(index=participants.index, dtype=object))
        .astype(str)
        .str.contains("INVALID", case=False, na=False)
    )
    participants["symptom_group"] = np.select(
        [
            participants["BDI"].le(LOW_BDI_MAX),
            participants["BDI"].ge(HIGH_BDI_MIN),
        ],
        ["low", "high"],
        default="intermediate",
    )
    participants.loc[participants["BDI"].isna(), "symptom_group"] = "missing"
    scid = participants["SCID"].fillna("").astype(str).str.strip().str.lower()
    participants["scid_status"] = np.select(
        [
            scid.eq("current mdd"),
            scid.eq("past mdd"),
            scid.str.contains("do not meet", na=False),
            scid.eq("no interview"),
        ],
        ["current_mdd", "past_mdd", "scid_non_mdd", "no_interview"],
        default="other_or_missing",
    )
    participants["clinical_group"] = np.select(
        [
            participants["scid_status"].eq("current_mdd"),
            participants["scid_status"].eq("past_mdd"),
            participants["scid_status"].eq("scid_non_mdd"),
            participants["symptom_group"].eq("high")
            & participants["scid_status"].eq("no_interview"),
            participants["symptom_group"].eq("low"),
        ],
        [
            "current_mdd",
            "past_mdd",
            "scid_non_mdd",
            "high_symptoms_no_interview",
            "low_symptom",
        ],
        default="other",
    )
    participants.loc[participants["invalid_record"], "clinical_group"] = "invalid"
    return participants


def inventory_runs(
    bids_root: Path, participants: Any, max_subjects: int | None
) -> Any:
    import pandas as pd

    participant_ids = set(participants["participant_id"].astype(str))
    files = sorted(bids_root.rglob("*_eeg.set"))
    rows: list[dict[str, Any]] = []
    for set_path in files:
        if "_task-rest_" not in set_path.name.lower():
            continue
        subject_match = re.search(r"(sub-[A-Za-z0-9]+)", str(set_path))
        run_match = re.search(r"_run-([A-Za-z0-9]+)_", set_path.name)
        if not subject_match:
            continue
        participant_id = subject_match.group(1)
        run = canonical_run(run_match.group(1) if run_match else "01")
        prefix = set_path.name[: -len("_eeg.set")]
        events_path = set_path.with_name(prefix + "_events.tsv")
        channels_path = set_path.with_name(prefix + "_channels.tsv")
        fdt_path = set_path.with_suffix(".fdt")
        rows.append(
            {
                "participant_id": participant_id,
                "run": run,
                "set_path": str(set_path.resolve()),
                "fdt_path": str(fdt_path.resolve()),
                "events_path": str(events_path.resolve()),
                "channels_path": str(channels_path.resolve()),
                "in_participants": participant_id in participant_ids,
                "set_exists": set_path.is_file(),
                "fdt_exists": fdt_path.is_file(),
                "events_exists": events_path.is_file(),
                "channels_exists": channels_path.is_file(),
            }
        )
    inventory = pd.DataFrame(rows)
    if inventory.empty:
        return inventory
    inventory = inventory.sort_values(["participant_id", "run"]).reset_index(drop=True)
    if max_subjects is not None:
        keep = (
            inventory["participant_id"].drop_duplicates().sort_values().head(max_subjects)
        )
        inventory = inventory.loc[inventory["participant_id"].isin(set(keep))].copy()
    return inventory


def montage_and_channel_types(raw: Any) -> tuple[list[str], list[str], list[str]]:
    import mne
    import numpy as np

    original_names = list(raw.ch_names)
    rename: dict[str, str] = {}
    for name in original_names:
        stripped = str(name).strip()
        if stripped != name:
            rename[name] = stripped
    if rename:
        raw.rename_channels(rename)

    type_map: dict[str, str] = {}
    for name in raw.ch_names:
        upper = name.upper()
        if upper in AUXILIARY_TYPES:
            type_map[name] = AUXILIARY_TYPES[upper]
        else:
            type_map[name] = "eeg"
    raw.set_channel_types(type_map, verbose="ERROR")

    montage = mne.channels.make_standard_montage("standard_1005")
    standard_lookup = {name.upper(): name for name in montage.ch_names}
    canonical_rename = {
        name: standard_lookup[name.upper()]
        for name in raw.ch_names
        if name.upper() in standard_lookup and name != standard_lookup[name.upper()]
    }
    if canonical_rename:
        raw.rename_channels(canonical_rename)
    raw.set_montage(montage, match_case=False, on_missing="ignore", verbose="ERROR")

    positioned: list[str] = []
    unpositioned: list[str] = []
    auxiliary: list[str] = []
    for index, name in enumerate(raw.ch_names):
        channel_type = raw.get_channel_types(picks=[index])[0]
        if channel_type != "eeg":
            auxiliary.append(name)
            continue
        xyz = np.asarray(raw.info["chs"][index]["loc"][:3], dtype=float)
        if np.all(np.isfinite(xyz)) and np.linalg.norm(xyz) > 0:
            positioned.append(name)
        else:
            unpositioned.append(name)
    if unpositioned:
        raw.set_channel_types({name: "misc" for name in unpositioned}, verbose="ERROR")
    return positioned, unpositioned, auxiliary


def detect_bad_channels(raw: Any, detector_sfreq: float) -> tuple[list[str], dict[str, Any]]:
    import numpy as np

    detector = raw.copy().pick("eeg")
    detector.filter(
        1.0,
        40.0,
        method="iir",
        iir_params={"order": 4, "ftype": "butter"},
        phase="zero",
        verbose="ERROR",
    )
    if detector.info["sfreq"] > detector_sfreq:
        detector.resample(detector_sfreq, npad="auto", verbose="ERROR")
    data = detector.get_data()
    finite_fraction = np.mean(np.isfinite(data), axis=1)
    safe = np.where(np.isfinite(data), data, np.nan)
    standard_deviation = np.nanstd(safe, axis=1)
    log_sd = np.log(np.maximum(standard_deviation, np.finfo(float).tiny))
    z_sd = robust_z(log_sd)

    filled = np.where(np.isfinite(data), data, 0.0)
    correlation = np.corrcoef(filled)
    np.fill_diagonal(correlation, np.nan)
    median_abs_correlation = np.nanmedian(np.abs(correlation), axis=1)
    z_correlation = robust_z(median_abs_correlation)

    flat = standard_deviation < 1e-10
    nonfinite = finite_fraction < 1.0
    bad_mask = flat | nonfinite | (np.abs(z_sd) > 3.5) | (z_correlation < -3.5)
    bads = [name for name, flag in zip(detector.ch_names, bad_mask) if flag]
    details = {
        "channel_names": detector.ch_names,
        "standard_deviation": standard_deviation.tolist(),
        "z_log_sd": z_sd.tolist(),
        "median_abs_correlation": median_abs_correlation.tolist(),
        "z_median_abs_correlation": z_correlation.tolist(),
        "finite_fraction": finite_fraction.tolist(),
        "bad_channels": bads,
    }
    return bads, details


def find_ica_artifacts(
    ica: Any, ica_raw: Any, max_exclude: int
) -> tuple[list[int], dict[str, Any]]:
    import numpy as np

    score_by_component: dict[int, float] = {}
    sources: dict[int, list[str]] = {}
    all_scores: dict[str, list[float]] = {}
    thresholds = {"eog": 0.30, "ecg": 0.25}
    auxiliary = [
        name
        for name, channel_type in zip(
            ica_raw.ch_names, ica_raw.get_channel_types()
        )
        if channel_type in {"eog", "ecg"}
    ]
    component_time_series = ica.get_sources(ica_raw).get_data()
    for channel_name in auxiliary:
        channel_type = ica_raw.get_channel_types(picks=[channel_name])[0]
        try:
            auxiliary_data = ica_raw.get_data(picks=[channel_name])[0]
            auxiliary_data = auxiliary_data - np.mean(auxiliary_data)
            component_centered = component_time_series - np.mean(
                component_time_series, axis=1, keepdims=True
            )
            denominator = np.sqrt(
                np.sum(component_centered**2, axis=1)
                * np.sum(auxiliary_data**2)
            )
            scores = np.divide(
                component_centered @ auxiliary_data,
                denominator,
                out=np.zeros(component_centered.shape[0], dtype=float),
                where=denominator > np.finfo(float).eps,
            )
            all_scores[channel_name] = scores.astype(float).tolist()
            threshold = thresholds[channel_type]
            indices = np.flatnonzero(np.abs(scores) >= threshold).tolist()
            for index in indices:
                score = float(abs(scores[int(index)]))
                if score > score_by_component.get(int(index), -np.inf):
                    score_by_component[int(index)] = score
                sources.setdefault(int(index), []).append(channel_name)
        except Exception as exc:
            warnings.warn(f"ICA artifact scoring failed for {channel_name}: {exc}")
    ordered = sorted(score_by_component, key=score_by_component.get, reverse=True)
    selected = ordered[:max_exclude]
    details = {
        "auxiliary_channels": auxiliary,
        "candidate_components": ordered,
        "selected_components": selected,
        "component_scores": {str(k): v for k, v in score_by_component.items()},
        "component_sources": {str(k): v for k, v in sources.items()},
        "all_component_correlations": all_scores,
        "absolute_correlation_thresholds": thresholds,
        "truncated_to_maximum": len(ordered) > max_exclude,
    }
    return selected, details


def run_cache_paths(output_root: Path, participant_id: str, run: str) -> tuple[Path, Path]:
    stem = f"{participant_id}_run-{run}"
    cache = output_root / "cache"
    return cache / f"{stem}_features.npz", cache / f"{stem}_metadata.json"


def atomic_npz(path: Path, arrays: dict[str, Any]) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def window_quality_control(
    raw: Any,
    windows: Sequence[dict[str, Any]],
    sfreq: float = 100.0,
) -> list[dict[str, Any]]:
    """Apply fixed, group-blind window artifact rules to cleaned broadband EEG."""
    import numpy as np

    quality_raw = raw.copy().pick("eeg")
    if quality_raw.info["sfreq"] > sfreq:
        quality_raw.resample(sfreq, npad="auto", verbose="ERROR")
    data = quality_raw.get_data()
    actual_sfreq = float(quality_raw.info["sfreq"])
    rows: list[dict[str, Any]] = []
    log_median_ptp: list[float] = []
    provisional: list[dict[str, Any]] = []
    for window in windows:
        first = int(round(float(window["start"]) * actual_sfreq))
        count = int(round((float(window["end"]) - float(window["start"])) * actual_sfreq))
        segment = data[:, first : first + count]
        if segment.shape[1] < max(2, count - 2):
            provisional.append(
                {
                    **window,
                    "finite": False,
                    "max_abs_uv": math.nan,
                    "median_ptp_uv": math.nan,
                    "fraction_channels_over_threshold": 1.0,
                }
            )
            log_median_ptp.append(math.nan)
            continue
        finite = bool(np.isfinite(segment).all())
        if finite:
            peak_to_peak = np.ptp(segment, axis=1)
            max_abs = np.max(np.abs(segment), axis=1)
            contaminated = (peak_to_peak > 200e-6) | (max_abs > 150e-6)
            median_ptp = float(np.median(peak_to_peak))
            log_value = float(np.log(max(median_ptp, np.finfo(float).tiny)))
            provisional.append(
                {
                    **window,
                    "finite": True,
                    "max_abs_uv": float(np.max(max_abs) * 1e6),
                    "median_ptp_uv": median_ptp * 1e6,
                    "fraction_channels_over_threshold": float(np.mean(contaminated)),
                }
            )
            log_median_ptp.append(log_value)
        else:
            provisional.append(
                {
                    **window,
                    "finite": False,
                    "max_abs_uv": math.nan,
                    "median_ptp_uv": math.nan,
                    "fraction_channels_over_threshold": 1.0,
                }
            )
            log_median_ptp.append(math.nan)

    robust_scores = robust_z(log_median_ptp)
    for row, robust_score in zip(provisional, robust_scores):
        reasons: list[str] = []
        if not row["finite"]:
            reasons.append("nonfinite")
        if row["fraction_channels_over_threshold"] > 0.20:
            reasons.append("absolute_amplitude")
        if np_isfinite(robust_score) and robust_score > 5.0:
            reasons.append("run_relative_amplitude")
        rows.append(
            {
                **row,
                "robust_log_median_ptp_z": float(robust_score),
                "accepted": not reasons,
                "rejection_reason": ";".join(reasons),
            }
        )
    return rows


def np_isfinite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except Exception:
        return False


def finite_mean(values: Iterable[Any]) -> float:
    import numpy as np

    array = np.asarray(list(values), dtype=float)
    finite = array[np.isfinite(array)]
    return float(np.mean(finite)) if finite.size else math.nan


def extract_envelope_features(
    raw: Any,
    accepted_windows: Sequence[dict[str, Any]],
    positioned_eeg: Sequence[str],
    pairs: Sequence[tuple[str, str]],
    config: Config,
) -> tuple[dict[str, Any], dict[str, Any]]:
    import numpy as np
    from scipy.signal import resample_poly

    upper_to_actual = {name.upper(): name for name in positioned_eeg}
    actual_pairs = [
        (upper_to_actual[left], upper_to_actual[right])
        for left, right in pairs
        if left in upper_to_actual and right in upper_to_actual
    ]
    pair_labels = [
        f"{left.upper()}__{right.upper()}" for left, right in actual_pairs
    ]
    if len(actual_pairs) < config.min_pairs:
        raise ValueError(
            f"Only {len(actual_pairs)} positioned bilateral pairs; "
            f"minimum is {config.min_pairs}"
        )

    arrays: dict[str, Any] = {
        "pair_names": np.asarray(pair_labels, dtype="U32"),
    }
    feature_metadata: dict[str, Any] = {
        "pair_names": pair_labels,
        "window_order": {},
        "condition_channel_standardization": {},
    }
    carrier_sfreq = max(100.0, config.feature_sfreq)
    for band_name, (low, high) in BANDS.items():
        band_raw = raw.copy().pick(list(positioned_eeg))
        band_raw.filter(
            low,
            high,
            method="iir",
            iir_params={"order": 4, "ftype": "butter"},
            phase="zero",
            verbose="ERROR",
        )
        if band_raw.info["sfreq"] != carrier_sfreq:
            band_raw.resample(carrier_sfreq, npad="auto", verbose="ERROR")
        band_raw.apply_hilbert(envelope=True, verbose="ERROR")
        envelopes = band_raw.get_data()
        source_sfreq = float(band_raw.info["sfreq"])
        name_to_index = {name: index for index, name in enumerate(band_raw.ch_names)}

        for condition in ("EC", "EO"):
            condition_windows = [
                window for window in accepted_windows if window["condition"] == condition
            ]
            segments: list[Any] = []
            kept_windows: list[dict[str, Any]] = []
            expected = int(round(config.window_sec * source_sfreq))
            for window in condition_windows:
                first = int(round(float(window["start"]) * source_sfreq))
                segment = envelopes[:, first : first + expected]
                if segment.shape[1] < expected:
                    continue
                if source_sfreq != config.feature_sfreq:
                    up = int(round(config.feature_sfreq))
                    down = int(round(source_sfreq))
                    segment = resample_poly(segment, up, down, axis=1)
                desired = int(round(config.window_sec * config.feature_sfreq))
                segment = segment[:, :desired]
                if segment.shape[1] != desired or not np.isfinite(segment).all():
                    continue
                segments.append(segment)
                kept_windows.append(window)

            key = f"{band_name}_{condition}"
            if not segments:
                arrays[key] = np.empty(
                    (0, int(round(config.window_sec * config.feature_sfreq)), len(actual_pairs)),
                    dtype=np.float32,
                )
                feature_metadata["window_order"][key] = []
                continue
            stacked = np.stack(segments, axis=0)
            channel_mean = np.mean(stacked, axis=(0, 2), keepdims=True)
            channel_sd = np.std(stacked, axis=(0, 2), ddof=0, keepdims=True)
            channel_sd = np.where(channel_sd > np.finfo(float).eps, channel_sd, 1.0)
            standardized = (stacked - channel_mean) / channel_sd
            pair_data = np.empty(
                (stacked.shape[0], stacked.shape[2], len(actual_pairs)), dtype=np.float32
            )
            for pair_index, (left, right) in enumerate(actual_pairs):
                left_index = name_to_index[left]
                right_index = name_to_index[right]
                pair_data[:, :, pair_index] = (
                    standardized[:, left_index, :] - standardized[:, right_index, :]
                ).astype(np.float32)
            arrays[key] = pair_data
            feature_metadata["window_order"][key] = [
                {
                    "window_id": int(window["window_id"]),
                    "block_index": int(window["block_index"]),
                    "start": float(window["start"]),
                    "end": float(window["end"]),
                }
                for window in kept_windows
            ]
            feature_metadata["condition_channel_standardization"][key] = {
                "mean_summary": {
                    "min": float(np.min(channel_mean)),
                    "median": float(np.median(channel_mean)),
                    "max": float(np.max(channel_mean)),
                },
                "sd_summary": {
                    "min": float(np.min(channel_sd)),
                    "median": float(np.median(channel_sd)),
                    "max": float(np.max(channel_sd)),
                },
            }
        del band_raw, envelopes
    return arrays, feature_metadata


def preprocess_one_run(row: dict[str, Any], config_dict: dict[str, Any]) -> dict[str, Any]:
    import mne
    import numpy as np

    mne.set_log_level("ERROR")
    config = Config(**config_dict)
    participant_id = str(row["participant_id"])
    run = canonical_run(row["run"])
    output_root = Path(config.output_root)
    npz_path, metadata_path = run_cache_paths(output_root, participant_id, run)
    result: dict[str, Any] = {
        "participant_id": participant_id,
        "run": run,
        "set_path": row["set_path"],
        "events_path": row["events_path"],
        "cache_npz": str(npz_path),
        "cache_metadata": str(metadata_path),
        "analysis_hash": config.analysis_hash(),
        "status": "error",
        "exclusion_reason": "",
        "error": "",
        "failure_stage": "",
    }
    if (
        not config.overwrite
        and npz_path.is_file()
        and metadata_path.is_file()
    ):
        try:
            cached = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (
                cached.get("analysis_hash") in config.compatible_analysis_hashes()
                and cached.get("status") == "included"
            ):
                cached["resumed_from_cache"] = True
                cached["cache_accepted_by_script_version"] = SCRIPT_VERSION
                return cached
        except Exception:
            pass

    try:
        stage = "input_validation"
        set_path = Path(row["set_path"])
        events_path = Path(row["events_path"])
        if not set_path.is_file():
            raise FileNotFoundError(set_path)
        if not events_path.is_file():
            result["status"] = "excluded"
            result["exclusion_reason"] = "missing_events_tsv"
            atomic_json(metadata_path, result)
            return result

        stage = "eeglab_import"
        raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose="ERROR")
        result["original_sfreq"] = float(raw.info["sfreq"])
        result["raw_duration_sec"] = float(raw.times[-1] + 1.0 / raw.info["sfreq"])
        result["n_original_channels"] = len(raw.ch_names)
        result["n_eeglab_annotations"] = int(len(raw.annotations))
        result["eeglab_annotation_descriptions"] = sorted(
            {str(item) for item in raw.annotations.description}
        )
        result["n_nonfinite_eeglab_annotation_durations"] = int(
            np.sum(~np.isfinite(np.asarray(raw.annotations.duration, dtype=float)))
        )
        # All analytic timing comes from the BIDS events.tsv. EEGLAB-internal
        # annotations are therefore redundant. Some ds003478 SET files encode
        # empty event fields as the literal category "nan"; allowing those
        # annotations to reach MNE filtering/ICA can raise KeyError('nan') in
        # version-dependent code paths. Clearing them changes no analytic
        # window or condition definition and keeps successful v1.1 caches
        # scientifically compatible.
        raw.set_annotations(None)

        stage = "raw_finite_audit"
        finite_fraction = float(np.mean(np.isfinite(raw.get_data())))
        result["raw_finite_fraction"] = finite_fraction
        if finite_fraction < 1.0:
            result["status"] = "excluded"
            result["exclusion_reason"] = "nonfinite_raw_samples"
            atomic_json(metadata_path, result)
            return result

        stage = "channel_typing_and_montage"
        positioned_eeg, unpositioned, auxiliary = montage_and_channel_types(raw)
        result["positioned_eeg_channels"] = positioned_eeg
        result["unpositioned_channels_retyped_misc"] = unpositioned
        result["auxiliary_channels"] = auxiliary
        result["n_positioned_eeg"] = len(positioned_eeg)
        if len(positioned_eeg) < config.min_positioned_eeg:
            result["status"] = "excluded"
            result["exclusion_reason"] = "insufficient_positioned_eeg_channels"
            atomic_json(metadata_path, result)
            return result

        stage = "bad_channel_detection"
        bads, detector_details = detect_bad_channels(raw, config.detector_sfreq)
        result["bad_channels"] = bads
        result["n_bad_channels"] = len(bads)
        result["bad_fraction"] = len(bads) / max(1, len(positioned_eeg))
        result["bad_channel_detector"] = detector_details
        if result["bad_fraction"] > config.max_bad_fraction:
            result["status"] = "excluded"
            result["exclusion_reason"] = "too_many_bad_channels"
            atomic_json(metadata_path, result)
            return result

        if bads:
            stage = "bad_channel_interpolation"
            raw.info["bads"] = bads
            raw.interpolate_bads(
                reset_bads=True,
                mode="accurate",
                origin="auto",
                method={"eeg": "spline"},
                verbose="ERROR",
            )
        if not np.isfinite(raw.get_data(picks="eeg")).all():
            raise RuntimeError("Nonfinite values after interpolation")

        ica_details: dict[str, Any] = {
            "skipped": bool(config.skip_ica),
            "selected_components": [],
        }
        if not config.skip_ica:
            from mne.preprocessing import ICA

            stage = "ica_preparation"
            ica_raw = raw.copy()
            ica_raw.filter(
                1.0,
                40.0,
                method="iir",
                iir_params={"order": 4, "ftype": "butter"},
                phase="zero",
                verbose="ERROR",
            )
            if ica_raw.info["sfreq"] > config.ica_sfreq:
                ica_raw.resample(config.ica_sfreq, npad="auto", verbose="ERROR")
            n_eeg = len(ica_raw.copy().pick("eeg").ch_names)
            n_components = min(config.max_ica_components, n_eeg - 1)
            ica = ICA(
                n_components=n_components,
                method="fastica",
                random_state=RANDOM_SEED,
                max_iter="auto",
            )
            stage = "ica_fit"
            ica.fit(
                ica_raw,
                picks="eeg",
                reject_by_annotation=False,
                verbose="ERROR",
            )
            stage = "ica_artifact_scoring"
            selected, ica_details = find_ica_artifacts(
                ica, ica_raw, config.max_ica_exclude
            )
            ica.exclude = selected
            if selected:
                stage = "ica_application"
                ica.apply(raw, exclude=selected, verbose="ERROR")
            ica_details["skipped"] = False
            ica_details["n_fitted_components"] = int(ica.n_components_)
            del ica_raw, ica
        result["ica"] = ica_details
        result["n_ica_excluded"] = len(ica_details.get("selected_components", []))

        stage = "final_filter_and_reference"
        raw.filter(
            0.5,
            45.0,
            method="iir",
            iir_params={"order": 4, "ftype": "butter"},
            phase="zero",
            verbose="ERROR",
        )
        raw.set_eeg_reference("average", projection=False, verbose="ERROR")
        if not np.isfinite(raw.get_data(picks="eeg")).all():
            raise RuntimeError("Nonfinite values after final preprocessing")

        stage = "bids_event_parsing"
        blocks = parse_event_blocks(events_path, result["raw_duration_sec"])
        stage = "condition_window_construction"
        windows = make_windows(blocks, config.window_sec, result["raw_duration_sec"])
        stage = "window_quality_control"
        window_qc = window_quality_control(raw, windows)
        accepted_windows = [window for window in window_qc if window["accepted"]]
        result["event_blocks"] = blocks
        result["window_qc"] = window_qc
        result["n_candidate_windows_EC"] = sum(
            window["condition"] == "EC" for window in windows
        )
        result["n_candidate_windows_EO"] = sum(
            window["condition"] == "EO" for window in windows
        )
        result["n_windows_EC"] = sum(
            window["condition"] == "EC" for window in accepted_windows
        )
        result["n_windows_EO"] = sum(
            window["condition"] == "EO" for window in accepted_windows
        )
        result["usable_EC_sec"] = result["n_windows_EC"] * config.window_sec
        result["usable_EO_sec"] = result["n_windows_EO"] * config.window_sec
        if result["n_windows_EC"] < config.min_primary_windows:
            result["status"] = "excluded"
            result["exclusion_reason"] = "insufficient_clean_EC_windows"
            atomic_json(metadata_path, result)
            return result

        upper_names = {name.upper() for name in positioned_eeg}
        available_pairs = [
            pair for pair in HOMOLOGOUS_PAIRS if set(pair).issubset(upper_names)
        ]
        stage = "envelope_feature_extraction"
        arrays, feature_metadata = extract_envelope_features(
            raw,
            accepted_windows,
            positioned_eeg,
            available_pairs,
            config,
        )
        result["feature_metadata"] = feature_metadata
        result["n_bilateral_pairs"] = len(feature_metadata["pair_names"])
        result["status"] = "included"
        result["exclusion_reason"] = ""
        result["failure_stage"] = ""
        result["resumed_from_cache"] = False
        stage = "cache_write"
        atomic_npz(npz_path, arrays)
        atomic_json(metadata_path, result)
        return result
    except Exception as exc:
        result["status"] = "error"
        result["failure_stage"] = stage
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        atomic_json(metadata_path, result)
        return result


def flatten_preprocessing_result(result: dict[str, Any]) -> dict[str, Any]:
    scalar_keys = [
        "participant_id",
        "run",
        "set_path",
        "events_path",
        "cache_npz",
        "cache_metadata",
        "analysis_hash",
        "status",
        "exclusion_reason",
        "error",
        "failure_stage",
        "resumed_from_cache",
        "cache_accepted_by_script_version",
        "original_sfreq",
        "raw_duration_sec",
        "n_original_channels",
        "n_eeglab_annotations",
        "n_nonfinite_eeglab_annotation_durations",
        "raw_finite_fraction",
        "n_positioned_eeg",
        "n_bad_channels",
        "bad_fraction",
        "n_ica_excluded",
        "n_candidate_windows_EC",
        "n_candidate_windows_EO",
        "n_windows_EC",
        "n_windows_EO",
        "usable_EC_sec",
        "usable_EO_sec",
        "n_bilateral_pairs",
    ]
    row = {key: result.get(key) for key in scalar_keys}
    for source, target in (
        ("bad_channels", "bad_channels"),
        ("unpositioned_channels_retyped_misc", "unpositioned_channels"),
        ("auxiliary_channels", "auxiliary_channels"),
    ):
        value = result.get(source, [])
        row[target] = ";".join(map(str, value)) if isinstance(value, list) else value
    selected = result.get("ica", {}).get("selected_components", [])
    row["ica_components"] = ";".join(map(str, selected))
    return row


def preprocessing_status_detail(result: dict[str, Any]) -> str:
    detail = result.get("exclusion_reason") or result.get("error", "")
    stage = result.get("failure_stage")
    if result.get("status") == "error" and stage:
        detail = f"{detail} [stage={stage}]"
    return str(detail)


def run_preprocessing(
    inventory: Any, config: Config, logger: logging.Logger
) -> list[dict[str, Any]]:
    rows = inventory.to_dict(orient="records")
    if not rows:
        return []
    results: list[dict[str, Any]] = []
    config_dict = dataclasses.asdict(config)
    logger.info(
        "Starting group-blind raw preprocessing: %d runs, %d worker(s)",
        len(rows),
        config.n_jobs,
    )
    if config.n_jobs == 1:
        for index, row in enumerate(rows, start=1):
            result = preprocess_one_run(row, config_dict)
            results.append(result)
            logger.info(
                "[%d/%d] %s run-%s: %s %s",
                index,
                len(rows),
                result["participant_id"],
                result["run"],
                result["status"],
                preprocessing_status_detail(result),
            )
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=config.n_jobs
        ) as executor:
            future_map = {
                executor.submit(preprocess_one_run, row, config_dict): row for row in rows
            }
            for index, future in enumerate(
                concurrent.futures.as_completed(future_map), start=1
            ):
                source = future_map[future]
                try:
                    result = future.result()
                except Exception as exc:
                    result = {
                        "participant_id": source["participant_id"],
                        "run": source["run"],
                        "status": "error",
                        "exclusion_reason": "",
                        "failure_stage": "worker_process",
                        "error": f"Worker failure: {type(exc).__name__}: {exc}",
                    }
                results.append(result)
                logger.info(
                    "[%d/%d] %s run-%s: %s %s",
                    index,
                    len(rows),
                    result["participant_id"],
                    result["run"],
                    result["status"],
                    preprocessing_status_detail(result),
                )
    return sorted(results, key=lambda item: (item["participant_id"], item["run"]))


def load_cached_preprocessing(inventory: Any, config: Config) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for row in inventory.to_dict(orient="records"):
        _, metadata_path = run_cache_paths(
            Path(config.output_root), row["participant_id"], canonical_run(row["run"])
        )
        if metadata_path.is_file():
            result = json.loads(metadata_path.read_text(encoding="utf-8"))
            if result.get("analysis_hash") in config.compatible_analysis_hashes():
                result["cache_accepted_by_script_version"] = SCRIPT_VERSION
                results.append(result)
    return sorted(results, key=lambda item: (item["participant_id"], item["run"]))


def cache_pair_names(npz_path: Path) -> list[str]:
    import numpy as np

    with np.load(npz_path, allow_pickle=False) as cache:
        return [str(item) for item in cache["pair_names"].tolist()]


def common_pair_names(included_results: Sequence[dict[str, Any]]) -> list[str]:
    intersections: set[str] | None = None
    for result in included_results:
        names = set(cache_pair_names(Path(result["cache_npz"])))
        intersections = names if intersections is None else intersections.intersection(names)
    if not intersections:
        return []
    ordered_labels = [f"{left}__{right}" for left, right in HOMOLOGOUS_PAIRS]
    return [name for name in ordered_labels if name in intersections]


def stable_row_seed(participant_id: str, run: str) -> int:
    digest = hashlib.sha256(f"{participant_id}|{run}|{RANDOM_SEED}".encode()).hexdigest()
    return int(digest[:8], 16)


def representation_training_rows(
    included_results: Sequence[dict[str, Any]],
    participants: Any,
    controls_only: bool,
) -> list[dict[str, Any]]:
    metadata = participants.set_index("participant_id")
    rows: list[dict[str, Any]] = []
    for result in included_results:
        participant_id = result["participant_id"]
        if result["run"] != "01" or participant_id not in metadata.index:
            continue
        participant = metadata.loc[participant_id]
        if bool(participant["invalid_record"]):
            continue
        if controls_only and participant["symptom_group"] != "low":
            continue
        rows.append(result)
    return rows


def fit_frozen_basis(
    training_rows: Sequence[dict[str, Any]],
    common_pairs: Sequence[str],
    pair_count: int | None,
    max_components: int,
    samples_per_run: int,
    basis_name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import numpy as np
    from sklearn.decomposition import PCA

    if not training_rows:
        raise ValueError(f"No training rows for {basis_name}")
    run_variances: list[Any] = []
    sampled: list[Any] = []
    for result in training_rows:
        path = Path(result["cache_npz"])
        with np.load(path, allow_pickle=False) as cache:
            available = [str(item) for item in cache["pair_names"].tolist()]
            index = {name: i for i, name in enumerate(available)}
            data = np.asarray(cache["alpha_EC"], dtype=float)
        selected_indices = [index[name] for name in common_pairs]
        data = data[:, :, selected_indices]
        flattened = data.reshape(-1, len(common_pairs))
        run_variances.append(np.var(flattened, axis=0, ddof=1))
        rng = np.random.default_rng(
            stable_row_seed(result["participant_id"], result["run"])
        )
        if flattened.shape[0] > samples_per_run:
            chosen = rng.choice(flattened.shape[0], samples_per_run, replace=False)
            flattened = flattened[chosen]
        sampled.append(flattened)

    variance_score = np.nanmedian(np.stack(run_variances, axis=0), axis=0)
    rank_indices = np.argsort(-variance_score, kind="stable")
    if pair_count is None:
        actual_count = len(common_pairs)
    else:
        actual_count = min(pair_count, len(common_pairs))
    selected_pair_indices = rank_indices[:actual_count]
    selected_pairs = [common_pairs[index] for index in selected_pair_indices]

    training_matrix = np.concatenate(sampled, axis=0)[:, selected_pair_indices]
    finite_rows = np.isfinite(training_matrix).all(axis=1)
    training_matrix = training_matrix[finite_rows]
    if training_matrix.shape[0] < 100:
        raise ValueError(f"Insufficient finite PCA samples for {basis_name}")
    n_components = min(max_components, training_matrix.shape[1])
    pca = PCA(n_components=n_components, svd_solver="full", random_state=RANDOM_SEED)
    pca.fit(training_matrix)
    basis = {
        "name": basis_name,
        "training_controls_only": basis_name.startswith("control_"),
        "training_n_runs": len(training_rows),
        "training_participants": sorted(
            {row["participant_id"] for row in training_rows}
        ),
        "selected_pairs": selected_pairs,
        "mean": pca.mean_.astype(float).tolist(),
        "components": pca.components_.astype(float).tolist(),
        "explained_variance": pca.explained_variance_.astype(float).tolist(),
        "explained_variance_ratio": pca.explained_variance_ratio_.astype(float).tolist(),
        "singular_values": pca.singular_values_.astype(float).tolist(),
    }
    rank_rows: list[dict[str, Any]] = []
    inverse_rank = {int(index): rank + 1 for rank, index in enumerate(rank_indices)}
    for index, pair_name in enumerate(common_pairs):
        rank_rows.append(
            {
                "basis": basis_name,
                "pair": pair_name,
                "variance_score_median_across_training_runs": float(
                    variance_score[index]
                ),
                "variance_rank": inverse_rank[index],
                "selected": pair_name in selected_pairs,
            }
        )
    return basis, rank_rows


def transform_with_basis(
    pair_data: Any,
    available_pairs: Sequence[str],
    basis: dict[str, Any],
    k: int,
) -> tuple[Any, Any]:
    import numpy as np

    index = {name: position for position, name in enumerate(available_pairs)}
    selected_indices = [index[name] for name in basis["selected_pairs"]]
    subset = np.asarray(pair_data[:, :, selected_indices], dtype=float)
    shape = subset.shape
    matrix = subset.reshape(-1, shape[-1])
    mean = np.asarray(basis["mean"], dtype=float)
    components = np.asarray(basis["components"], dtype=float)[:k]
    transformed = (matrix - mean) @ components.T
    transformed = transformed.reshape(shape[0], shape[1], components.shape[0])
    weights = np.asarray(basis["explained_variance_ratio"], dtype=float)[:k]
    weights = weights / np.sum(weights)
    return transformed, weights


def resample_feature_time(data: Any, source_sfreq: float, target_sfreq: float) -> Any:
    import numpy as np
    from scipy.signal import resample_poly

    if math.isclose(source_sfreq, target_sfreq):
        return np.asarray(data, dtype=float)
    source_int = int(round(source_sfreq))
    target_int = int(round(target_sfreq))
    return resample_poly(data, target_int, source_int, axis=1)


def autocorrelation_vector(values: Any, max_lag: int) -> Any:
    import numpy as np

    values = np.asarray(values, dtype=float)
    values = values - np.mean(values)
    denominator = float(np.dot(values, values))
    if denominator <= np.finfo(float).eps:
        return np.full(max_lag, np.nan)
    result = np.empty(max_lag, dtype=float)
    for lag in range(1, max_lag + 1):
        result[lag - 1] = float(np.dot(values[:-lag], values[lag:]) / denominator)
    return result


def univariate_window_metrics(
    values: Any, sfreq: float, edge_trim_sec: float
) -> dict[str, float]:
    import numpy as np
    from scipy.signal import periodogram

    values = np.asarray(values, dtype=float)
    trim = int(round(edge_trim_sec * sfreq))
    if trim > 0 and values.size > 2 * trim + 5:
        values = values[trim:-trim]
    if values.size < 10 or not np.isfinite(values).all():
        return {
            "lag200": math.nan,
            "ar1": math.nan,
            "iat_2s": math.nan,
            "acw50_sec": math.nan,
            "acf_decay_tau_sec": math.nan,
            "lf_fraction": math.nan,
        }
    centered = values - np.mean(values)
    lag_200 = max(1, int(round(0.2 * sfreq)))
    max_lag = min(int(round(2.0 * sfreq)), values.size // 3)
    acf = autocorrelation_vector(centered, max_lag)
    lag200 = float(acf[lag_200 - 1]) if lag_200 <= len(acf) else math.nan

    denominator = float(np.dot(centered[:-1], centered[:-1]))
    ar1 = (
        float(np.dot(centered[:-1], centered[1:]) / denominator)
        if denominator > np.finfo(float).eps
        else math.nan
    )

    positive_sequence: list[float] = []
    for item in acf:
        if not np.isfinite(item) or item <= 0:
            break
        positive_sequence.append(float(item))
    iat = (1.0 + 2.0 * sum(positive_sequence)) / sfreq

    acw50 = math.nan
    previous = 1.0
    for lag, value in enumerate(acf, start=1):
        if np.isfinite(value) and value <= 0.5:
            if previous == value:
                crossing = float(lag)
            else:
                crossing = (lag - 1) + (previous - 0.5) / (previous - value)
            acw50 = crossing / sfreq
            break
        previous = float(value)
    if not np_isfinite(acw50) and np.all(np.isfinite(acf)):
        acw50 = max_lag / sfreq

    positive_lags = np.arange(1, len(acf) + 1)[
        np.isfinite(acf) & (acf > 0.05) & (acf < 0.999)
    ]
    tau = math.nan
    if positive_lags.size >= 2:
        y = np.log(acf[positive_lags - 1])
        slope, _ = np.polyfit(positive_lags / sfreq, y, 1)
        if slope < 0:
            tau = float(-1.0 / slope)

    frequencies, power = periodogram(
        centered, fs=sfreq, detrend="linear", scaling="spectrum"
    )
    positive = frequencies > 0
    low = positive & (frequencies <= 0.625)
    total_power = float(np.sum(power[positive]))
    lf_fraction = (
        float(np.sum(power[low]) / total_power)
        if total_power > np.finfo(float).eps
        else math.nan
    )
    return {
        "lag200": lag200,
        "ar1": ar1,
        "iat_2s": float(iat),
        "acw50_sec": float(acw50),
        "acf_decay_tau_sec": tau,
        "lf_fraction": lf_fraction,
    }


def cross_validated_var_r2(data: Any, ridge: float = 1e-3) -> float:
    import numpy as np

    data = np.asarray(data, dtype=float)
    if data.ndim != 3 or data.shape[0] < 2 or data.shape[1] < 5:
        return math.nan
    squared_error = 0.0
    baseline_error = 0.0
    for held_out in range(data.shape[0]):
        train = np.delete(data, held_out, axis=0)
        train_x = train[:, :-1, :].reshape(-1, data.shape[2])
        train_y = train[:, 1:, :].reshape(-1, data.shape[2])
        test_x = data[held_out, :-1, :]
        test_y = data[held_out, 1:, :]
        x_mean = np.mean(train_x, axis=0)
        y_mean = np.mean(train_y, axis=0)
        centered_x = train_x - x_mean
        centered_y = train_y - y_mean
        gram = centered_x.T @ centered_x
        penalty = ridge * np.trace(gram) / max(1, gram.shape[0])
        regularized_gram = gram + max(penalty, 1e-12) * np.eye(gram.shape[0])
        coefficients = np.linalg.pinv(regularized_gram) @ centered_x.T @ centered_y
        predicted = (test_x - x_mean) @ coefficients + y_mean
        squared_error += float(np.sum((test_y - predicted) ** 2))
        baseline_error += float(np.sum((test_y - y_mean) ** 2))
    if baseline_error <= np.finfo(float).eps:
        return math.nan
    return float(1.0 - squared_error / baseline_error)


def gaussian_lagged_information(data: Any, ridge: float = 1e-6) -> float:
    import numpy as np

    data = np.asarray(data, dtype=float)
    if data.ndim != 3 or data.shape[1] < 5:
        return math.nan
    x = data[:, :-1, :].reshape(-1, data.shape[2])
    y = data[:, 1:, :].reshape(-1, data.shape[2])
    joint = np.concatenate([x, y], axis=1)
    covariance = np.cov(joint, rowvar=False)
    dimension = x.shape[1]
    scale = float(np.trace(covariance) / max(1, covariance.shape[0]))
    regularizer = max(ridge * scale, np.finfo(float).eps)
    covariance = covariance + regularizer * np.eye(covariance.shape[0])
    covariance_x = covariance[:dimension, :dimension]
    covariance_y = covariance[dimension:, dimension:]
    sign_x, log_x = np.linalg.slogdet(covariance_x)
    sign_y, log_y = np.linalg.slogdet(covariance_y)
    sign_joint, log_joint = np.linalg.slogdet(covariance)
    if min(sign_x, sign_y, sign_joint) <= 0:
        return math.nan
    return float(0.5 * (log_x + log_y - log_joint) / dimension)


def evaluate_state_data(
    state_data: Any,
    weights: Any,
    participant_id: str,
    run: str,
    condition: str,
    band: str,
    representation: str,
    sfreq: float,
    edge_trim_sec: float,
    store_components: bool = True,
    window_sec: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import numpy as np

    state_data = np.asarray(state_data, dtype=float)
    weights = np.asarray(weights, dtype=float)
    weights = weights / np.sum(weights)
    metric_names = (
        "lag200",
        "ar1",
        "iat_2s",
        "acw50_sec",
        "acf_decay_tau_sec",
        "lf_fraction",
    )
    window_rows: list[dict[str, Any]] = []
    component_values: dict[int, dict[str, list[float]]] = {
        component: {metric: [] for metric in metric_names}
        for component in range(state_data.shape[2])
    }
    for window_index in range(state_data.shape[0]):
        weighted_values = {metric: 0.0 for metric in metric_names}
        weighted_finite = {metric: 0.0 for metric in metric_names}
        for component in range(state_data.shape[2]):
            metrics = univariate_window_metrics(
                state_data[window_index, :, component], sfreq, edge_trim_sec
            )
            for metric in metric_names:
                component_values[component][metric].append(metrics[metric])
                if np_isfinite(metrics[metric]):
                    weighted_values[metric] += weights[component] * metrics[metric]
                    weighted_finite[metric] += weights[component]
            if store_components:
                window_rows.append(
                    {
                        "participant_id": participant_id,
                        "run": run,
                        "condition": condition,
                        "band": band,
                        "representation": representation,
                        "sfreq": sfreq,
                        "window_sec": window_sec,
                        "window_index": window_index,
                        "component": f"PC{component + 1}",
                        **metrics,
                    }
                )
        weighted_metrics = {
            metric: (
                weighted_values[metric] / weighted_finite[metric]
                if weighted_finite[metric] > 0
                else math.nan
            )
            for metric in metric_names
        }
        window_rows.append(
            {
                "participant_id": participant_id,
                "run": run,
                "condition": condition,
                "band": band,
                "representation": representation,
                "sfreq": sfreq,
                "window_sec": window_sec,
                "window_index": window_index,
                "component": "weighted",
                **weighted_metrics,
            }
        )

    run_rows: list[dict[str, Any]] = []
    if store_components:
        for component in range(state_data.shape[2]):
            run_rows.append(
                {
                    "participant_id": participant_id,
                    "run": run,
                    "condition": condition,
                    "band": band,
                    "representation": representation,
                    "sfreq": sfreq,
                    "window_sec": window_sec,
                    "component": f"PC{component + 1}",
                    "n_windows": state_data.shape[0],
                    **{
                        metric: finite_mean(component_values[component][metric])
                        for metric in metric_names
                    },
                    "predict_r2": math.nan,
                    "gaussian_lag_information": math.nan,
                }
            )
    weighted_window_rows = [
        row for row in window_rows if row["component"] == "weighted"
    ]
    run_rows.append(
        {
            "participant_id": participant_id,
            "run": run,
            "condition": condition,
            "band": band,
            "representation": representation,
            "sfreq": sfreq,
            "window_sec": window_sec,
            "component": "weighted",
            "n_windows": state_data.shape[0],
            **{
                metric: finite_mean(
                    row[metric] for row in weighted_window_rows
                )
                for metric in metric_names
            },
            "predict_r2": cross_validated_var_r2(state_data),
            "gaussian_lag_information": gaussian_lagged_information(state_data),
        }
    )
    return window_rows, run_rows


def build_bases_and_metrics(
    included_results: Sequence[dict[str, Any]],
    participants: Any,
    config: Config,
    logger: logging.Logger,
) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    import numpy as np
    import pandas as pd

    common_pairs = common_pair_names(included_results)
    if len(common_pairs) < config.min_pairs:
        raise RuntimeError(
            f"Only {len(common_pairs)} bilateral pairs are common across included runs"
        )
    control_rows = representation_training_rows(
        included_results, participants, controls_only=True
    )
    pooled_rows = representation_training_rows(
        included_results, participants, controls_only=False
    )
    logger.info(
        "Fitting frozen bases from run 1: %d low-BDI runs; %d all-group runs",
        len(control_rows),
        len(pooled_rows),
    )
    bases: dict[str, dict[str, Any]] = {}
    pair_rank_rows: list[dict[str, Any]] = []
    basis_specs = [
        ("control_pca16", control_rows, 16),
        ("control_pca24", control_rows, config.primary_pair_count),
        ("control_pca_all", control_rows, None),
        ("pooled_pca24", pooled_rows, config.primary_pair_count),
    ]
    for name, training, pair_count in basis_specs:
        basis, ranks = fit_frozen_basis(
            training,
            common_pairs,
            pair_count,
            config.pca_max_components,
            config.pca_samples_per_run,
            name,
        )
        bases[name] = basis
        pair_rank_rows.extend(ranks)

    loading_rows: list[dict[str, Any]] = []
    for basis_name, basis in bases.items():
        components = np.asarray(basis["components"], dtype=float)
        for component in range(components.shape[0]):
            for pair_index, pair_name in enumerate(basis["selected_pairs"]):
                loading_rows.append(
                    {
                        "basis": basis_name,
                        "component": f"PC{component + 1}",
                        "pair": pair_name,
                        "loading": float(components[component, pair_index]),
                        "explained_variance_ratio": float(
                            basis["explained_variance_ratio"][component]
                        ),
                    }
                )

    # Primary plus targeted robustness checks.  Keeping this explicit prevents
    # an accidental garden of forking paths.
    metric_specs: list[dict[str, Any]] = []
    for condition in ("EC", "EO"):
        for band in BANDS:
            metric_specs.append(
                {
                    "basis": "control_pca24",
                    "k": 3,
                    "representation": "control_pca24_k3",
                    "condition": condition,
                    "band": band,
                    "sfreq": 5.0,
                }
            )
    metric_specs.extend(
        [
            {
                "basis": "control_pca24",
                "k": 3,
                "representation": "control_pca24_k3",
                "condition": "EC",
                "band": "alpha",
                "sfreq": 10.0,
            },
            {
                "basis": "control_pca24",
                "k": 1,
                "representation": "control_pca24_k1",
                "condition": "EC",
                "band": "alpha",
                "sfreq": 5.0,
            },
            {
                "basis": "control_pca24",
                "k": 5,
                "representation": "control_pca24_k5",
                "condition": "EC",
                "band": "alpha",
                "sfreq": 5.0,
            },
            {
                "basis": "control_pca16",
                "k": 3,
                "representation": "control_pca16_k3",
                "condition": "EC",
                "band": "alpha",
                "sfreq": 5.0,
            },
            {
                "basis": "control_pca_all",
                "k": 3,
                "representation": "control_pca_all_k3",
                "condition": "EC",
                "band": "alpha",
                "sfreq": 5.0,
            },
            {
                "basis": "pooled_pca24",
                "k": 3,
                "representation": "pooled_pca24_k3",
                "condition": "EC",
                "band": "alpha",
                "sfreq": 5.0,
            },
            {
                "basis": None,
                "k": None,
                "representation": "pair_mean24",
                "condition": "EC",
                "band": "alpha",
                "sfreq": 5.0,
            },
            {
                "basis": "control_pca24",
                "k": 3,
                "representation": "control_pca24_k3_window10s",
                "condition": "EC",
                "band": "alpha",
                "sfreq": 5.0,
                "split_half_windows": True,
                "window_sec": 10.0,
            },
            {
                "basis": "control_pca24",
                "k": 3,
                "representation": "time_shuffled_control",
                "condition": "EC",
                "band": "alpha",
                "sfreq": 5.0,
                "time_shuffle": True,
            },
        ]
    )
    unique_specs = {
        (
            spec["basis"],
            spec["k"],
            spec["representation"],
            spec["condition"],
            spec["band"],
            spec["sfreq"],
        ): spec
        for spec in metric_specs
    }
    metric_specs = list(unique_specs.values())

    window_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    primary_pairs = bases["control_pca24"]["selected_pairs"]
    for result_index, result in enumerate(included_results, start=1):
        path = Path(result["cache_npz"])
        with np.load(path, allow_pickle=False) as cache:
            available_pairs = [str(item) for item in cache["pair_names"].tolist()]
            cached_arrays = {
                key: np.asarray(cache[key], dtype=float)
                for key in cache.files
                if key != "pair_names"
            }
        for spec in metric_specs:
            key = f"{spec['band']}_{spec['condition']}"
            pair_data = cached_arrays.get(key)
            if pair_data is None or pair_data.shape[0] == 0:
                continue
            if spec["basis"] is None:
                pair_index = {name: index for index, name in enumerate(available_pairs)}
                indices = [pair_index[name] for name in primary_pairs]
                state = pair_data[:, :, indices]
                weights = np.ones(len(indices), dtype=float) / len(indices)
                store_components = False
            else:
                basis = bases[spec["basis"]]
                state, weights = transform_with_basis(
                    pair_data, available_pairs, basis, int(spec["k"])
                )
                store_components = True
            state = resample_feature_time(
                state, config.feature_sfreq, float(spec["sfreq"])
            )
            if spec.get("split_half_windows"):
                midpoint = state.shape[1] // 2
                if midpoint >= 10 and state.shape[1] == 2 * midpoint:
                    state = np.concatenate(
                        [state[:, :midpoint, :], state[:, midpoint:, :]], axis=0
                    )
            if spec.get("time_shuffle"):
                seed_text = (
                    f"{result['participant_id']}|{result['run']}|"
                    f"{spec['representation']}|{RANDOM_SEED}"
                )
                seed = int(hashlib.sha256(seed_text.encode()).hexdigest()[:8], 16)
                rng = np.random.default_rng(seed)
                shuffled = np.empty_like(state)
                for window_index in range(state.shape[0]):
                    order = rng.permutation(state.shape[1])
                    shuffled[window_index] = state[window_index, order, :]
                state = shuffled
            windows, runs = evaluate_state_data(
                state,
                weights,
                result["participant_id"],
                result["run"],
                spec["condition"],
                spec["band"],
                spec["representation"],
                float(spec["sfreq"]),
                config.metric_edge_trim_sec,
                store_components=store_components,
                window_sec=float(spec.get("window_sec", config.window_sec)),
            )
            window_rows.extend(windows)
            run_rows.extend(runs)
        logger.info(
            "Temporal metrics [%d/%d]: %s run-%s",
            result_index,
            len(included_results),
            result["participant_id"],
            result["run"],
        )
    basis_payload = {
        "analysis_hash": config.analysis_hash(),
        "common_pairs": common_pairs,
        "bases": bases,
        "metric_specs": metric_specs,
    }
    return (
        pd.DataFrame(window_rows),
        pd.DataFrame(run_rows),
        pd.DataFrame(pair_rank_rows),
        pd.DataFrame(loading_rows),
        basis_payload,
    )


def zscore_series(values: Any) -> Any:
    import numpy as np
    import pandas as pd

    values = pd.to_numeric(values, errors="coerce")
    mean = float(values.mean())
    sd = float(values.std(ddof=0))
    if not np.isfinite(sd) or sd <= np.finfo(float).eps:
        return values * 0.0
    return (values - mean) / sd


def make_analysis_table(run_metrics: Any, participants: Any, preprocessing_qc: Any) -> Any:
    import numpy as np
    import pandas as pd

    table = run_metrics.merge(participants, on="participant_id", how="left", validate="many_to_one")
    quality_columns = [
        "participant_id",
        "run",
        "status",
        "n_bad_channels",
        "bad_fraction",
        "n_windows_EC",
        "n_windows_EO",
        "usable_EC_sec",
        "usable_EO_sec",
        "n_ica_excluded",
    ]
    available_quality = [column for column in quality_columns if column in preprocessing_qc]
    table = table.merge(
        preprocessing_qc[available_quality],
        on=["participant_id", "run"],
        how="left",
        suffixes=("", "_preproc"),
        validate="many_to_one",
    )
    table = table.loc[~table["invalid_record"].fillna(True)].copy()
    table["high_bdi"] = table["symptom_group"].eq("high").astype(float)
    table["run02"] = table["run"].eq("02").astype(float)
    for column in ("age", "sex", "BDI", "STAI", "n_bad_channels", "bad_fraction"):
        table[column] = pd.to_numeric(table[column], errors="coerce")
    table["age_missing"] = table["age"].isna().astype(float)
    table["age_imputed"] = table["age"].fillna(table["age"].median())
    table["sex_missing"] = table["sex"].isna().astype(float)
    table["sex_imputed"] = table["sex"].fillna(table["sex"].median())
    table["age_z"] = zscore_series(table["age_imputed"])
    table["sex_z"] = zscore_series(table["sex_imputed"])
    table["BDI_z"] = zscore_series(table["BDI"])
    table["STAI_z"] = zscore_series(table["STAI"])
    table["n_windows_z"] = zscore_series(table["n_windows"])
    table["bad_fraction_z"] = zscore_series(table["bad_fraction"].fillna(0.0))
    table["n_bad_channels_z"] = zscore_series(
        table["n_bad_channels"].fillna(table["n_bad_channels"].median())
    )
    table["participant_numeric"] = (
        table["participant_id"].astype("category").cat.codes.astype(float)
    )
    return table


def fit_linear_model(
    data: Any,
    outcome: str,
    predictors: Sequence[str],
    target: str,
    covariance: str,
    cluster_column: str = "participant_id",
) -> dict[str, Any]:
    import numpy as np
    import pandas as pd
    from scipy.stats import t as student_t

    required = [outcome, *predictors]
    if covariance == "cluster":
        required.append(cluster_column)
    model_data = data[required].copy()
    for column in [outcome, *predictors]:
        model_data[column] = pd.to_numeric(model_data[column], errors="coerce")
    model_data = model_data.dropna()
    result: dict[str, Any] = {
        "outcome": outcome,
        "target": target,
        "predictors_requested": ";".join(predictors),
        "predictors": "",
        "covariance": covariance,
        "n_rows": len(model_data),
        "n_participants": (
            model_data[cluster_column].nunique()
            if cluster_column in model_data
            else len(model_data)
        ),
        "estimate": math.nan,
        "standard_error": math.nan,
        "ci_low": math.nan,
        "ci_high": math.nan,
        "test_statistic": math.nan,
        "df": math.nan,
        "p_value": math.nan,
        "standardized_estimate": math.nan,
        "model_status": "error",
    }
    if target not in predictors:
        result["model_status"] = "target_not_in_predictors"
        return result
    n = len(model_data)
    used_predictors: list[str] = []
    design = np.ones((n, 1), dtype=float)
    for predictor in predictors:
        column = model_data[predictor].to_numpy(dtype=float)[:, None]
        if float(np.std(column)) <= np.finfo(float).eps:
            if predictor == target:
                result["model_status"] = "target_has_no_variation"
                return result
            continue
        candidate = np.column_stack([design, column])
        if np.linalg.matrix_rank(candidate) > np.linalg.matrix_rank(design):
            design = candidate
            used_predictors.append(predictor)
    result["predictors"] = ";".join(used_predictors)
    if target not in used_predictors:
        result["model_status"] = "target_not_identifiable"
        return result
    p = len(used_predictors) + 1
    if n <= p + 2:
        result["model_status"] = "insufficient_rows"
        return result
    y = model_data[outcome].to_numpy(dtype=float)
    x = design
    if np.linalg.matrix_rank(x) < x.shape[1]:
        result["model_status"] = "rank_deficient"
        return result
    xtx_inverse = np.linalg.inv(x.T @ x)
    beta = xtx_inverse @ x.T @ y
    residual = y - x @ beta
    if covariance == "HC3":
        leverage = np.sum((x @ xtx_inverse) * x, axis=1)
        adjusted = residual / np.maximum(1.0 - leverage, 1e-8)
        meat = x.T @ ((adjusted**2)[:, None] * x)
        variance = xtx_inverse @ meat @ xtx_inverse
        degrees_freedom = n - p
    elif covariance == "cluster":
        clusters = model_data[cluster_column].astype(str).to_numpy()
        unique_clusters = np.unique(clusters)
        if unique_clusters.size < 8:
            result["model_status"] = "insufficient_clusters"
            return result
        meat = np.zeros((p, p), dtype=float)
        for cluster in unique_clusters:
            mask = clusters == cluster
            score = x[mask].T @ residual[mask]
            meat += np.outer(score, score)
        correction = (
            unique_clusters.size
            / (unique_clusters.size - 1)
            * (n - 1)
            / (n - p)
        )
        variance = correction * xtx_inverse @ meat @ xtx_inverse
        degrees_freedom = unique_clusters.size - 1
    else:
        raise ValueError(f"Unknown covariance type: {covariance}")
    target_index = 1 + used_predictors.index(target)
    estimate = float(beta[target_index])
    standard_error = float(math.sqrt(max(0.0, variance[target_index, target_index])))
    statistic = estimate / standard_error if standard_error > 0 else math.nan
    p_value = (
        float(2.0 * student_t.sf(abs(statistic), degrees_freedom))
        if np_isfinite(statistic)
        else math.nan
    )
    critical = float(student_t.ppf(0.975, degrees_freedom))
    outcome_sd = float(np.std(y, ddof=1))
    result.update(
        {
            "estimate": estimate,
            "standard_error": standard_error,
            "ci_low": estimate - critical * standard_error,
            "ci_high": estimate + critical * standard_error,
            "test_statistic": statistic,
            "df": float(degrees_freedom),
            "p_value": p_value,
            "standardized_estimate": (
                estimate / outcome_sd
                if outcome_sd > np.finfo(float).eps
                else math.nan
            ),
            "model_status": "ok",
        }
    )
    return result


def hedges_g(high: Any, low: Any) -> float:
    import numpy as np

    high = np.asarray(high, dtype=float)
    low = np.asarray(low, dtype=float)
    high = high[np.isfinite(high)]
    low = low[np.isfinite(low)]
    if high.size < 2 or low.size < 2:
        return math.nan
    pooled_variance = (
        (high.size - 1) * np.var(high, ddof=1)
        + (low.size - 1) * np.var(low, ddof=1)
    ) / (high.size + low.size - 2)
    if pooled_variance <= np.finfo(float).eps:
        return math.nan
    d = (np.mean(high) - np.mean(low)) / math.sqrt(pooled_variance)
    correction = 1.0 - 3.0 / (4.0 * (high.size + low.size) - 9.0)
    return float(correction * d)


def adjusted_permutation_p(
    data: Any,
    outcome: str,
    group: str,
    covariates: Sequence[str],
    permutations: int,
) -> float:
    import numpy as np
    import pandas as pd

    columns = [outcome, group, *covariates]
    if "sex_imputed" in data.columns and "sex_imputed" not in columns:
        columns.append("sex_imputed")
    subset = data[columns].copy()
    for column in columns:
        subset[column] = pd.to_numeric(subset[column], errors="coerce")
    subset = subset.dropna()
    if subset[group].nunique() != 2 or len(subset) < 12 or permutations <= 0:
        return math.nan
    y = subset[outcome].to_numpy(dtype=float)
    g = subset[group].to_numpy(dtype=int)
    reduced_design = np.column_stack(
        [np.ones(len(subset)), *[subset[c].to_numpy(dtype=float) for c in covariates]]
    )
    full_design = np.column_stack([reduced_design, g])
    reduced_fitted = reduced_design @ np.linalg.pinv(reduced_design) @ y
    reduced_residual = y - reduced_fitted
    observed = float((np.linalg.pinv(full_design) @ y)[-1])
    strata = subset["sex_imputed"].to_numpy() if "sex_imputed" in subset else np.zeros(len(subset))
    rng = np.random.default_rng(RANDOM_SEED)
    extreme = 0
    for _ in range(permutations):
        permuted_residual = reduced_residual.copy()
        for level in np.unique(strata):
            indices = np.flatnonzero(strata == level)
            permuted_residual[indices] = rng.permutation(
                permuted_residual[indices]
            )
        permuted_y = reduced_fitted + permuted_residual
        statistic = float((np.linalg.pinv(full_design) @ permuted_y)[-1])
        extreme += abs(statistic) >= abs(observed)
    return float((extreme + 1) / (permutations + 1))


def benjamini_hochberg(values: Any) -> Any:
    import numpy as np

    values = np.asarray(values, dtype=float)
    result = np.full(values.shape, np.nan, dtype=float)
    finite_indices = np.flatnonzero(np.isfinite(values))
    if finite_indices.size == 0:
        return result
    finite_values = values[finite_indices]
    order = np.argsort(finite_values)
    ranked = finite_values[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    original_order = np.empty_like(adjusted)
    original_order[order] = adjusted
    result[finite_indices] = original_order
    return result


def add_fdr_by_family(table: Any) -> Any:
    import pandas as pd

    if table.empty:
        table["q_value"] = []
        return table
    pieces: list[Any] = []
    for _, family in table.groupby("multiplicity_family", dropna=False, sort=False):
        family = family.copy()
        if family["multiplicity_family"].iloc[0] == "primary_prespecified":
            family["q_value"] = family["p_value"]
        else:
            family["q_value"] = benjamini_hochberg(family["p_value"].to_numpy())
        pieces.append(family)
    return pd.concat(pieces, ignore_index=True)


def primary_metric_subset(table: Any, component: str = "weighted") -> Any:
    return table.loc[
        table["representation"].eq(PRIMARY_REPRESENTATION)
        & table["condition"].eq(PRIMARY_CONDITION)
        & table["band"].eq(PRIMARY_BAND)
        & table["sfreq"].eq(5.0)
        & table["component"].eq(component)
    ].copy()


def group_model(
    data: Any,
    outcome: str,
    run: str | None,
    model_id: str,
    family: str,
    permutations: int = 0,
) -> dict[str, Any]:
    subset = data.loc[data["symptom_group"].isin(["low", "high"])].copy()
    if run is not None:
        subset = subset.loc[subset["run"].eq(run)].copy()
        predictors = [
            "high_bdi",
            "age_z",
            "age_missing",
            "sex_z",
            "n_windows_z",
            "bad_fraction_z",
        ]
        covariance = "HC3"
    else:
        predictors = [
            "high_bdi",
            "run02",
            "age_z",
            "age_missing",
            "sex_z",
            "n_windows_z",
            "bad_fraction_z",
        ]
        covariance = "cluster"
    result = fit_linear_model(
        subset, outcome, predictors, "high_bdi", covariance
    )
    result.update(
        {
            "model_id": model_id,
            "model_family": "symptom_group",
            "multiplicity_family": family,
            "run_scope": run if run is not None else "combined",
            "expected_direction": "negative",
            "n_low": int(
                subset.loc[subset["symptom_group"].eq("low"), "participant_id"].nunique()
            ),
            "n_high": int(
                subset.loc[subset["symptom_group"].eq("high"), "participant_id"].nunique()
            ),
            "mean_low": float(
                subset.loc[subset["symptom_group"].eq("low"), outcome].mean()
            ),
            "mean_high": float(
                subset.loc[subset["symptom_group"].eq("high"), outcome].mean()
            ),
            "hedges_g_high_minus_low": hedges_g(
                subset.loc[subset["symptom_group"].eq("high"), outcome],
                subset.loc[subset["symptom_group"].eq("low"), outcome],
            ),
            "permutation_p": math.nan,
        }
    )
    if permutations > 0 and run is not None:
        result["permutation_p"] = adjusted_permutation_p(
            subset,
            outcome,
            "high_bdi",
            [
                "age_z",
                "age_missing",
                "sex_z",
                "n_windows_z",
                "bad_fraction_z",
            ],
            permutations,
        )
    return result


def run_primary_and_secondary_models(
    analysis_table: Any, config: Config
) -> Any:
    import pandas as pd

    primary = primary_metric_subset(analysis_table)
    outcomes = [
        "lag200",
        "ar1",
        "iat_2s",
        "acw50_sec",
        "acf_decay_tau_sec",
        "lf_fraction",
        "predict_r2",
        "gaussian_lag_information",
    ]
    rows: list[dict[str, Any]] = []
    for outcome in outcomes:
        for run, scope in (("02", "confirmatory_run2"), ("01", "discovery_run1")):
            family = (
                "primary_prespecified"
                if outcome == PRIMARY_OUTCOME and run == PRIMARY_SESSION
                else "convergent_session_tests"
            )
            rows.append(
                group_model(
                    primary,
                    outcome,
                    run,
                    f"{scope}_{outcome}",
                    family,
                    config.permutations
                    if outcome == PRIMARY_OUTCOME and run == PRIMARY_SESSION
                    else 0,
                )
            )
        rows.append(
            group_model(
                primary,
                outcome,
                None,
                f"combined_repeated_{outcome}",
                "convergent_combined_tests",
            )
        )
    return add_fdr_by_family(pd.DataFrame(rows))


def run_dimensional_models(analysis_table: Any) -> Any:
    import pandas as pd

    primary = primary_metric_subset(analysis_table)
    outcomes = [
        "lag200",
        "iat_2s",
        "acw50_sec",
        "predict_r2",
        "gaussian_lag_information",
        "lf_fraction",
    ]
    rows: list[dict[str, Any]] = []
    common_covariates = [
        "run02",
        "age_z",
        "age_missing",
        "sex_z",
        "n_windows_z",
        "bad_fraction_z",
    ]
    for outcome in outcomes:
        result = fit_linear_model(
            primary,
            outcome,
            ["BDI_z", *common_covariates],
            "BDI_z",
            "cluster",
        )
        result.update(
            {
                "model_id": f"dimensional_BDI_{outcome}",
                "model_family": "dimensional_bdi",
                "multiplicity_family": "dimensional_outcomes",
                "expected_direction": "negative",
            }
        )
        rows.append(result)
        result = fit_linear_model(
            primary,
            outcome,
            ["BDI_z", "STAI_z", *common_covariates],
            "BDI_z",
            "cluster",
        )
        result.update(
            {
                "model_id": f"BDI_adjusted_for_STAI_{outcome}",
                "model_family": "specificity_bdi_given_stai",
                "multiplicity_family": "specificity_outcomes",
                "expected_direction": "negative",
            }
        )
        rows.append(result)
        result = fit_linear_model(
            primary,
            outcome,
            ["STAI_z", "BDI_z", *common_covariates],
            "STAI_z",
            "cluster",
        )
        result.update(
            {
                "model_id": f"STAI_adjusted_for_BDI_{outcome}",
                "model_family": "specificity_stai_given_bdi",
                "multiplicity_family": "specificity_outcomes",
                "expected_direction": "not_prespecified",
            }
        )
        rows.append(result)
    return add_fdr_by_family(pd.DataFrame(rows))


def run_clinical_models(analysis_table: Any) -> Any:
    import pandas as pd

    primary = primary_metric_subset(analysis_table)
    comparisons = {
        "current_mdd_vs_low": {"current_mdd"},
        "past_mdd_vs_low": {"past_mdd"},
        "confirmed_mdd_vs_low": {"current_mdd", "past_mdd"},
        "scid_non_mdd_vs_low": {"scid_non_mdd"},
        "high_uninterviewed_vs_low": {"high_symptoms_no_interview"},
    }
    rows: list[dict[str, Any]] = []
    for comparison, target_groups in comparisons.items():
        subset = primary.loc[
            primary["clinical_group"].eq("low_symptom")
            | primary["clinical_group"].isin(target_groups)
        ].copy()
        subset["clinical_target"] = subset["clinical_group"].isin(target_groups).astype(float)
        result = fit_linear_model(
            subset,
            PRIMARY_OUTCOME,
            [
                "clinical_target",
                "run02",
                "age_z",
                "age_missing",
                "sex_z",
                "n_windows_z",
                "bad_fraction_z",
            ],
            "clinical_target",
            "cluster",
        )
        result.update(
            {
                "model_id": comparison,
                "model_family": "clinical_validation",
                "multiplicity_family": "clinical_comparisons",
                "expected_direction": "negative",
                "n_reference_participants": int(
                    subset.loc[
                        subset["clinical_group"].eq("low_symptom"), "participant_id"
                    ].nunique()
                ),
                "n_target_participants": int(
                    subset.loc[subset["clinical_target"].eq(1), "participant_id"].nunique()
                ),
            }
        )
        rows.append(result)
    return add_fdr_by_family(pd.DataFrame(rows))


def run_robustness_models(analysis_table: Any) -> Any:
    import pandas as pd

    candidates = analysis_table.loc[
        analysis_table["component"].eq("weighted")
        & analysis_table["run"].eq("02")
    ].copy()
    grouping = [
        "representation",
        "condition",
        "band",
        "sfreq",
        "window_sec",
    ]
    rows: list[dict[str, Any]] = []
    for keys, subset in candidates.groupby(grouping, sort=True):
        representation, condition, band, sfreq, window_sec = keys
        identifier = (
            f"{representation}_{condition}_{band}_{sfreq:g}Hz_{window_sec:g}s"
        )
        result = group_model(
            subset,
            PRIMARY_OUTCOME,
            "02",
            identifier,
            "robustness_specs",
        )
        result.update(
            {
                "representation": representation,
                "condition": condition,
                "band": band,
                "sfreq": sfreq,
                "window_sec": window_sec,
                "is_primary_specification": (
                    representation == PRIMARY_REPRESENTATION
                    and condition == PRIMARY_CONDITION
                    and band == PRIMARY_BAND
                    and float(sfreq) == 5.0
                ),
            }
        )
        rows.append(result)

    exploratory = analysis_table.loc[
        analysis_table["representation"].eq(PRIMARY_REPRESENTATION)
        & analysis_table["condition"].eq(PRIMARY_CONDITION)
        & analysis_table["band"].eq(PRIMARY_BAND)
        & analysis_table["sfreq"].eq(5.0)
        & analysis_table["run"].eq("02")
        & analysis_table["component"].isin(["PC1", "PC2", "PC3"])
    ]
    for component, subset in exploratory.groupby("component"):
        result = group_model(
            subset,
            PRIMARY_OUTCOME,
            "02",
            f"exploratory_{component}",
            "component_exploration",
        )
        result.update(
            {
                "representation": PRIMARY_REPRESENTATION,
                "condition": PRIMARY_CONDITION,
                "band": PRIMARY_BAND,
                "sfreq": 5.0,
                "window_sec": 20.0,
                "component": component,
                "is_primary_specification": False,
            }
        )
        rows.append(result)

    covariate_data = primary_metric_subset(analysis_table)
    covariate_data = covariate_data.loc[
        covariate_data["run"].eq("02")
        & covariate_data["symptom_group"].isin(["low", "high"])
    ].copy()
    for identifier, predictors in (
        ("covariate_unadjusted", ["high_bdi"]),
        (
            "covariate_age_sex",
            ["high_bdi", "age_z", "age_missing", "sex_z"],
        ),
    ):
        result = fit_linear_model(
            covariate_data,
            PRIMARY_OUTCOME,
            predictors,
            "high_bdi",
            "HC3",
        )
        result.update(
            {
                "model_id": identifier,
                "model_family": "covariate_sensitivity",
                "multiplicity_family": "covariate_sensitivity",
                "run_scope": "02",
                "expected_direction": "negative",
                "representation": PRIMARY_REPRESENTATION,
                "condition": PRIMARY_CONDITION,
                "band": PRIMARY_BAND,
                "sfreq": 5.0,
                "window_sec": 20.0,
                "is_primary_specification": False,
                "n_low": int(
                    covariate_data.loc[
                        covariate_data["symptom_group"].eq("low"), "participant_id"
                    ].nunique()
                ),
                "n_high": int(
                    covariate_data.loc[
                        covariate_data["symptom_group"].eq("high"), "participant_id"
                    ].nunique()
                ),
            }
        )
        rows.append(result)
    return add_fdr_by_family(pd.DataFrame(rows))


def icc_2_1(matrix: Any) -> float:
    import numpy as np

    matrix = np.asarray(matrix, dtype=float)
    matrix = matrix[np.isfinite(matrix).all(axis=1)]
    n, k = matrix.shape if matrix.ndim == 2 else (0, 0)
    if n < 4 or k < 2:
        return math.nan
    grand = float(np.mean(matrix))
    subject_means = np.mean(matrix, axis=1)
    rater_means = np.mean(matrix, axis=0)
    ss_subject = k * float(np.sum((subject_means - grand) ** 2))
    ss_rater = n * float(np.sum((rater_means - grand) ** 2))
    residual = (
        matrix
        - subject_means[:, None]
        - rater_means[None, :]
        + grand
    )
    ss_error = float(np.sum(residual**2))
    ms_subject = ss_subject / (n - 1)
    ms_rater = ss_rater / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))
    denominator = (
        ms_subject
        + (k - 1) * ms_error
        + k * (ms_rater - ms_error) / n
    )
    return (
        float((ms_subject - ms_error) / denominator)
        if abs(denominator) > np.finfo(float).eps
        else math.nan
    )


def reliability_table(analysis_table: Any) -> Any:
    import pandas as pd
    from scipy.stats import pearsonr, spearmanr

    primary = primary_metric_subset(analysis_table)
    outcomes = [
        "lag200",
        "iat_2s",
        "acw50_sec",
        "predict_r2",
        "gaussian_lag_information",
        "lf_fraction",
    ]
    rows: list[dict[str, Any]] = []
    for outcome in outcomes:
        pivot = primary.pivot_table(
            index="participant_id", columns="run", values=outcome, aggfunc="first"
        )
        if {"01", "02"}.issubset(pivot.columns):
            paired = pivot[["01", "02"]].dropna()
        else:
            paired = pivot.iloc[0:0]
        if len(paired) >= 4:
            pearson = pearsonr(paired["01"], paired["02"])
            spearman = spearmanr(paired["01"], paired["02"])
            pearson_r, pearson_p = float(pearson.statistic), float(pearson.pvalue)
            spearman_rho, spearman_p = (
                float(spearman.statistic),
                float(spearman.pvalue),
            )
        else:
            pearson_r = pearson_p = spearman_rho = spearman_p = math.nan
        rows.append(
            {
                "outcome": outcome,
                "n_paired": len(paired),
                "pearson_r": pearson_r,
                "pearson_p": pearson_p,
                "spearman_rho": spearman_rho,
                "spearman_p": spearman_p,
                "icc_2_1_absolute_agreement": icc_2_1(paired.to_numpy()),
                "mean_run1": float(paired["01"].mean()) if len(paired) else math.nan,
                "mean_run2": float(paired["02"].mean()) if len(paired) else math.nan,
            }
        )
    return pd.DataFrame(rows)


def subject_metric_table(analysis_table: Any) -> Any:
    import pandas as pd

    primary = primary_metric_subset(analysis_table)
    metric_columns = [
        "lag200",
        "ar1",
        "iat_2s",
        "acw50_sec",
        "acf_decay_tau_sec",
        "lf_fraction",
        "predict_r2",
        "gaussian_lag_information",
    ]
    metadata_columns = [
        "participant_id",
        "sex",
        "age",
        "BDI",
        "STAI",
        "SCID",
        "SCID_notes",
        "HamD",
        "symptom_group",
        "scid_status",
        "clinical_group",
    ]
    metadata = (
        primary[metadata_columns]
        .drop_duplicates("participant_id")
        .set_index("participant_id")
    )
    aggregate = primary.groupby("participant_id")[metric_columns].mean()
    run_count = primary.groupby("participant_id")["run"].nunique().rename("n_runs")
    return metadata.join(aggregate).join(run_count).reset_index()


def run_all_statistics(
    analysis_table: Any, config: Config
) -> tuple[Any, Any, Any, Any, Any, Any]:
    primary_models = run_primary_and_secondary_models(analysis_table, config)
    dimensional_models = run_dimensional_models(analysis_table)
    clinical_models = run_clinical_models(analysis_table)
    robustness_models = run_robustness_models(analysis_table)
    reliability = reliability_table(analysis_table)
    subjects = subject_metric_table(analysis_table)
    return (
        primary_models,
        dimensional_models,
        clinical_models,
        robustness_models,
        reliability,
        subjects,
    )


def save_csv(table: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8", float_format="%.10g")


def preprocessing_window_table(results: Sequence[dict[str, Any]]) -> Any:
    import pandas as pd

    rows: list[dict[str, Any]] = []
    for result in results:
        for window in result.get("window_qc", []):
            rows.append(
                {
                    "participant_id": result["participant_id"],
                    "run": result["run"],
                    **window,
                }
            )
    return pd.DataFrame(rows)


def create_figures(
    analysis_table: Any,
    primary_models: Any,
    subject_metrics: Any,
    output_root: Path,
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(output_root / "matplotlib_cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figure_dir = output_root / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )

    primary = primary_metric_subset(analysis_table)
    run2 = primary.loc[
        primary["run"].eq("02") & primary["symptom_group"].isin(["low", "high"])
    ]
    if not run2.empty:
        rng = np.random.default_rng(RANDOM_SEED)
        fig, axis = plt.subplots(figsize=(6.4, 4.7))
        for position, group in enumerate(("low", "high")):
            values = run2.loc[run2["symptom_group"].eq(group), PRIMARY_OUTCOME].dropna()
            jitter = rng.normal(0, 0.045, len(values))
            axis.scatter(
                np.full(len(values), position) + jitter,
                values,
                s=22,
                alpha=0.58,
                color="#3973ac" if group == "low" else "#b8453f",
                edgecolor="none",
            )
            if len(values):
                axis.errorbar(
                    position,
                    values.mean(),
                    yerr=1.96 * values.sem() if len(values) > 1 else 0,
                    fmt="o",
                    markersize=7,
                    color="black",
                    capsize=4,
                    zorder=5,
                )
        axis.set_xticks([0, 1], ["Low BDI (<7)", "High BDI (>=13)"])
        axis.set_ylabel("200-ms temporal persistence (lag correlation)")
        axis.set_title("Independent run 2: prespecified primary outcome")
        fig.tight_layout()
        fig.savefig(figure_dir / "01_primary_run2_group_comparison.png")
        fig.savefig(figure_dir / "01_primary_run2_group_comparison.pdf")
        plt.close(fig)

    forest_ids = [
        "discovery_run1_lag200",
        "confirmatory_run2_lag200",
        "combined_repeated_lag200",
    ]
    forest = primary_models.loc[primary_models["model_id"].isin(forest_ids)].copy()
    forest = forest.loc[
        forest["model_status"].eq("ok")
        & forest["estimate"].map(np_isfinite)
        & forest["ci_low"].map(np_isfinite)
        & forest["ci_high"].map(np_isfinite)
    ]
    if not forest.empty:
        forest["order"] = forest["model_id"].map(
            {name: index for index, name in enumerate(forest_ids)}
        )
        forest = forest.sort_values("order")
        fig, axis = plt.subplots(figsize=(7.0, 4.4))
        y = np.arange(len(forest))
        estimate = forest["estimate"].to_numpy(dtype=float)
        lower = forest["ci_low"].to_numpy(dtype=float)
        upper = forest["ci_high"].to_numpy(dtype=float)
        axis.errorbar(
            estimate,
            y,
            xerr=np.vstack([estimate - lower, upper - estimate]),
            fmt="o",
            capsize=4,
            color="#333333",
        )
        axis.axvline(0, color="#999999", linewidth=1, linestyle="--")
        axis.set_yticks(
            y,
            [
                "Run 1 (representation learning / discovery)",
                "Run 2 (independent confirmation)",
                "Both runs (cluster-robust)",
            ],
        )
        axis.invert_yaxis()
        axis.set_xlabel("Adjusted high-minus-low BDI effect")
        axis.set_title("Session replication of the 200-ms persistence effect")
        fig.tight_layout()
        fig.savefig(figure_dir / "02_session_effect_forest.png")
        fig.savefig(figure_dir / "02_session_effect_forest.pdf")
        plt.close(fig)

    if {"BDI", "lag200"}.issubset(subject_metrics.columns):
        scatter = subject_metrics[["BDI", "lag200"]].dropna()
        if len(scatter) >= 5:
            fig, axis = plt.subplots(figsize=(6.4, 4.7))
            axis.scatter(
                scatter["BDI"],
                scatter["lag200"],
                s=25,
                alpha=0.65,
                color="#5555aa",
                edgecolor="none",
            )
            coefficients = np.polyfit(scatter["BDI"], scatter["lag200"], 1)
            x = np.linspace(scatter["BDI"].min(), scatter["BDI"].max(), 100)
            axis.plot(x, np.polyval(coefficients, x), color="black", linewidth=1.5)
            axis.set_xlabel("BDI")
            axis.set_ylabel("Mean 200-ms temporal persistence")
            axis.set_title("Dimensional association (descriptive)")
            fig.tight_layout()
            fig.savefig(figure_dir / "03_dimensional_BDI.png")
            fig.savefig(figure_dir / "03_dimensional_BDI.pdf")
            plt.close(fig)

    pivot = primary.pivot_table(
        index="participant_id", columns="run", values=PRIMARY_OUTCOME, aggfunc="first"
    )
    if {"01", "02"}.issubset(pivot.columns):
        paired = pivot[["01", "02"]].dropna()
        if len(paired) >= 5:
            fig, axis = plt.subplots(figsize=(5.4, 5.0))
            axis.scatter(
                paired["01"],
                paired["02"],
                s=24,
                alpha=0.62,
                color="#2e8b78",
                edgecolor="none",
            )
            lower = float(min(paired["01"].min(), paired["02"].min()))
            upper = float(max(paired["01"].max(), paired["02"].max()))
            axis.plot([lower, upper], [lower, upper], "--", color="#999999")
            axis.set_xlabel("Run 1 persistence")
            axis.set_ylabel("Run 2 persistence")
            axis.set_title("Within-participant run reliability")
            axis.set_aspect("equal", adjustable="box")
            fig.tight_layout()
            fig.savefig(figure_dir / "04_run_reliability.png")
            fig.savefig(figure_dir / "04_run_reliability.pdf")
            plt.close(fig)


def format_number(value: Any, digits: int = 3) -> str:
    if not np_isfinite(value):
        return "NA"
    return f"{float(value):.{digits}f}"


def format_p(value: Any) -> str:
    if not np_isfinite(value):
        return "NA"
    value = float(value)
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def result_by_id(table: Any, model_id: str) -> dict[str, Any]:
    subset = table.loc[table["model_id"].eq(model_id)]
    return subset.iloc[0].to_dict() if not subset.empty else {}


def evidence_label(primary: dict[str, Any]) -> str:
    if primary.get("model_status") != "ok":
        return "判定不能（主モデルを推定できなかった）"
    estimate = float(primary["estimate"])
    p_value = float(primary["p_value"])
    if estimate < 0 and p_value < 0.05:
        return "主仮説を支持"
    if estimate < 0:
        return "方向は仮説と一致するが、確証には不十分"
    return "主仮説を支持しない（推定方向が反対またはゼロ）"


def write_report(
    output_root: Path,
    config: Config,
    inventory: Any,
    participants: Any,
    preprocessing_qc: Any,
    analysis_table: Any,
    primary_models: Any,
    dimensional_models: Any,
    clinical_models: Any,
    robustness_models: Any,
    reliability: Any,
) -> None:
    primary = result_by_id(primary_models, "confirmatory_run2_lag200")
    run1 = result_by_id(primary_models, "discovery_run1_lag200")
    combined = result_by_id(primary_models, "combined_repeated_lag200")
    dimensional = result_by_id(
        dimensional_models, "BDI_adjusted_for_STAI_lag200"
    )
    clinical = result_by_id(clinical_models, "confirmed_mdd_vs_low")
    rel = reliability.loc[reliability["outcome"].eq("lag200")]
    rel_row = rel.iloc[0].to_dict() if not rel.empty else {}

    robust_valid = robustness_models.loc[
        robustness_models["model_status"].eq("ok")
        & ~robustness_models.get(
            "is_primary_specification", False
        ).fillna(False)
        & robustness_models["condition"].eq(PRIMARY_CONDITION)
        & robustness_models["band"].eq(PRIMARY_BAND)
        & ~robustness_models["representation"].eq("time_shuffled_control")
        & ~robustness_models["model_id"].astype(str).str.startswith("exploratory_")
    ]
    negative_robust = int((robust_valid["estimate"] < 0).sum()) if len(robust_valid) else 0
    included = preprocessing_qc.loc[preprocessing_qc["status"].eq("included")]
    excluded = preprocessing_qc.loc[preprocessing_qc["status"].eq("excluded")]
    errors = preprocessing_qc.loc[preprocessing_qc["status"].eq("error")]

    lines = [
        "# 強化検証レポート：うつ症状とEEG短時間スケール時間持続性",
        "",
        f"生成日時: {dt.datetime.now().astimezone().isoformat(timespec='seconds')}",
        "",
        "## 結論",
        "",
        f"**{evidence_label(primary)}**",
        "",
        (
            "独立確認用run 2における高BDI群−低BDI群の調整済み効果は "
            f"{format_number(primary.get('estimate'))} "
            f"(95% CI {format_number(primary.get('ci_low'))} to "
            f"{format_number(primary.get('ci_high'))}, "
            f"two-sided p={format_p(primary.get('p_value'))}, "
            f"permutation p={format_p(primary.get('permutation_p'))}) だった。"
        ),
        (
            "負の値は、高BDI群で200 ms後の時間持続性が低いという事前仮説に対応する。"
        ),
        "",
        "この結果は観察研究上の候補表現型の検証であり、診断バイオマーカー、"
        "因果効果、うつ病に固有の機序を単独で確立するものではない。",
        "",
        "## 解析の独立性",
        "",
        "- 入力は元のEEGLAB .set/.fdt、BIDS events.tsv、participants.tsvのみ。",
        "- 旧前処理済みフォルダ、旧QC CSV、旧効果量は入力にも閾値決定にも使用していない。",
        "- 群ラベルを用いず全runに同一の前処理・除外規則を適用した。",
        "- 左右差表現は低BDI群のrun 1だけで学習し、固定後にrun 2を検定した。",
        "- 主検定はtwo-sided。探索的検定にはBenjamini–Hochberg FDRを付した。",
        "",
        "## 対象とデータフロー",
        "",
        f"- participants.tsv: {len(participants)} 行",
        f"- 発見したRest EEG: {len(inventory)} run / {inventory['participant_id'].nunique()} 人",
        f"- 前処理・主解析に採用: {len(included)} run / {included['participant_id'].nunique()} 人",
        f"- 固定基準で除外: {len(excluded)} run",
        f"- 技術エラー: {len(errors)} run",
        f"- 主モデルrun 2: low n={primary.get('n_low', 'NA')}, high n={primary.get('n_high', 'NA')}",
        "",
        "## 主解析と収束的検証",
        "",
        "|解析|調整済み効果|95% CI|p|標準化効果|",
        "|---|---:|---:|---:|---:|",
        (
            f"|run 1（表現学習・発見）|{format_number(run1.get('estimate'))}|"
            f"{format_number(run1.get('ci_low'))} to {format_number(run1.get('ci_high'))}|"
            f"{format_p(run1.get('p_value'))}|{format_number(run1.get('standardized_estimate'))}|"
        ),
        (
            f"|run 2（独立確認、主検定）|{format_number(primary.get('estimate'))}|"
            f"{format_number(primary.get('ci_low'))} to {format_number(primary.get('ci_high'))}|"
            f"{format_p(primary.get('p_value'))}|{format_number(primary.get('standardized_estimate'))}|"
        ),
        (
            f"|両run（被験者cluster-robust）|{format_number(combined.get('estimate'))}|"
            f"{format_number(combined.get('ci_low'))} to {format_number(combined.get('ci_high'))}|"
            f"{format_p(combined.get('p_value'))}|{format_number(combined.get('standardized_estimate'))}|"
        ),
        "",
        (
            f"事前指定以外の有効なrobustness仕様 {len(robust_valid)} 個のうち、"
            f"{negative_robust} 個で効果方向が負だった。各p値とFDR q値は"
            "17_robustness_and_components.csvを参照。"
        ),
        "",
        "## 臨床的妥当性と特異性",
        "",
        (
            "BDI効果（STAI調整後）: "
            f"beta={format_number(dimensional.get('estimate'))}, "
            f"p={format_p(dimensional.get('p_value'))}, "
            f"q={format_p(dimensional.get('q_value'))}。"
        ),
        (
            "SCID確認MDD（current+past）対low symptom: "
            f"beta={format_number(clinical.get('estimate'))}, "
            f"p={format_p(clinical.get('p_value'))}, "
            f"q={format_p(clinical.get('q_value'))}。"
        ),
        (
            "この二つが同方向であれば、単なる閾値群差ではなく、症状量と臨床状態の"
            "双方に収束する。ただしSTAI調整後に消失する場合は、うつ特異性ではなく"
            "内在化症状全般の指標である可能性を明記する。"
        ),
        "",
        "## run間信頼性",
        "",
        (
            f"lag200: paired n={rel_row.get('n_paired', 'NA')}, "
            f"Pearson r={format_number(rel_row.get('pearson_r'))}, "
            f"ICC(2,1)={format_number(rel_row.get('icc_2_1_absolute_agreement'))}。"
        ),
        "",
        "## 固定した主仕様",
        "",
        "- ECの8–12 Hz Hilbert envelopeをrun・condition内で電極別標準化。",
        "- 事前指定の左右相同電極差を作成。",
        "- 低BDI run 1の分散上位24対から3成分PCAを学習。",
        "- 3成分の説明分散重み付き200 ms lag correlationを主アウトカムとした。",
        "- run 2で high BDI >=13 対 low BDI <7 を年齢、sexコード、"
        "有効窓数、坏電極割合で調整。",
        "- PCA成分数、電極対数、PCA学習群、非PCA表現、10 Hz、EO、"
        "10秒窓、theta/beta、時間順序shuffleを感度・陰性対照として評価。",
        "",
        "## 重要な解釈上の制約",
        "",
        "- run 2は同一参加者内の独立sessionであり、外部コホート再現ではない。",
        "- sexはparticipants.tsvの数値コードをカテゴリ共変量として扱い、"
        "コードの性別ラベル自体は推定していない。",
        "- 中間BDI群は主な二群比較から除外したが、次元BDIモデルには含めた。",
        "- sub-038はparticipants.tsvでINVALID PARTICIPANTと明記されているため除外。",
        "- 多数の探索結果のうち有意なものだけを本文に採用しないこと。",
        "- 主結果が非有意でも、探索仕様に合わせて主張を変更しないこと。",
        "",
        "## 出力の読み方",
        "",
        "- 14_primary_and_convergent_models.csv: 主検定、run再現、収束指標",
        "- 15_dimensional_and_specificity_models.csv: BDI次元効果、STAI特異性",
        "- 16_clinical_validation_models.csv: SCID群による臨床検証",
        "- 17_robustness_and_components.csv: 表現依存性、帯域、EO、成分探索",
        "- 18_run_reliability.csv: run間相関とICC",
        "- figures/: 論文確認用の主要図",
        "",
        "## 実行上の注意",
        "",
        (
            "ICAを省略したデバッグ実行。論文用結果として使用しない。"
            if config.skip_ica
            else "ICAを含む完全前処理で実行。"
        ),
        "",
    ]
    (output_root / "19_STRONG_VALIDATION_REPORT.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def write_manuscript_methods(output_root: Path, config: Config) -> None:
    text = f"""# Manuscript-ready Methods (analysis generated by this pipeline)

## Design and confirmatory hypothesis

We tested the preregistered-style hypothesis that depressive symptom burden is
associated with reduced short-timescale temporal persistence of bilateral
alpha-envelope dynamics. The primary outcome was the 200-ms lag correlation of
a frozen low-dimensional bilateral state representation during eyes-closed
rest. To separate representation learning from hypothesis testing, electrode
pair selection and principal-component weights were estimated using only the
low-BDI (<7) group in run 1. All weights were then frozen before the
confirmatory high-BDI (>=13) versus low-BDI comparison in run 2. The run-2 test
was evaluated with a two-sided alpha of .05; the directional prediction was a
negative high-minus-low coefficient.

## EEG preprocessing

Original EEGLAB SET/FDT recordings were imported at their native sampling
rate. Auxiliary HEOG, VEOG, and ECG/EKG channels were typed separately.
Standard 10-05 coordinates were assigned by channel label; channels without a
valid standard coordinate were not used as EEG channels. On a 1-40-Hz,
100-Hz copy, bad channels were detected without clinical labels using a flat
signal criterion, robust z scores of log standard deviation (absolute z >3.5),
and robust z scores of median absolute interchannel correlation (z <-3.5).
Runs with more than {config.max_bad_fraction:.0%} bad positioned EEG channels
were excluded. Detected channels were spherical-spline interpolated, with
finite-valued output required. FastICA was fitted to a 1-40-Hz, 100-Hz copy
using at most {config.max_ica_components} components and a fixed random seed.
Components correlated with recorded ocular or cardiac auxiliaries were ranked
by absolute association, and no more than {config.max_ica_exclude} components
were removed. Data were then 0.5-45-Hz filtered and average-referenced.

Condition blocks were reconstructed from BIDS event labels. Nonoverlapping
{config.window_sec:g}-s windows fully contained within a block were formed.
Windows were rejected by fixed group-blind rules if more than 20% of channels
exceeded 200 microvolts peak-to-peak or 150 microvolts absolute amplitude, if
samples were nonfinite, or if the robust within-run log median peak-to-peak
score exceeded 5. Runs required at least {config.min_primary_windows}
accepted eyes-closed windows.

## Bilateral states and temporal metrics

For theta (4-7 Hz), alpha (8-12 Hz), and beta (13-30 Hz), Hilbert envelopes
were estimated and resampled to {config.feature_sfreq:g} Hz. Each channel was
standardized within run and condition before computing a priori left-minus-
right homologous electrode-pair signals. In low-BDI run 1, pairs were ranked
by the median within-run variance and the first
{config.primary_pair_count} pairs were retained. PCA was fitted without access
to high-BDI data; the first three frozen components were applied to every run.
The primary state-persistence score was the explained-variance-weighted mean
of component-wise lag correlation at exactly 200 ms after trimming
{config.metric_edge_trim_sec:g} s from each window edge. Convergent outcomes
were AR(1) persistence, the positive integrated autocorrelation time to 2 s,
autocorrelation half-width and exponential decay time, low-frequency envelope
power fraction, leave-one-window-out VAR(1) prediction R-squared, and
regularized Gaussian lagged information.

## Statistical analysis

The independent run-2 group model adjusted for age, a missing-age indicator,
the numerical sex category in participants.tsv, accepted-window count, and
bad-channel fraction. Heteroskedasticity-consistent HC3 standard errors were
used. Run 1 was reported as a representation-learning/discovery session, and a
combined repeated-run model used participant-clustered standard errors. A
sex-stratified, covariate-residualized permutation test
({config.permutations} permutations) accompanied the primary model.
Dimensional BDI models included the intermediate group; specificity models
mutually adjusted BDI and STAI. Clinical validation compared SCID-confirmed
current and/or past MDD with the low-symptom reference. Exploratory and
robustness families used Benjamini-Hochberg false-discovery-rate correction.
Sensitivity analyses varied PCA dimensionality, retained pair count, PCA
training population, PCA versus pairwise representation, sampling rate,
window length, condition, and frequency band; within-window time shuffling was
used as a negative control. Unadjusted and age/sex-only models assessed
dependence on quality covariates. Run reliability was quantified by Pearson
and Spearman correlations and ICC(2,1).
"""
    (output_root / "20_MANUSCRIPT_METHODS.md").write_text(text, encoding="utf-8")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_root = Path.home() / "Desktop" / "ds003478"
    parser = argparse.ArgumentParser(
        description=(
            "Raw-to-results strong validation of reduced short-timescale EEG "
            "persistence as a candidate depressive phenotype."
        )
    )
    parser.add_argument(
        "--bids-root",
        type=Path,
        default=default_root,
        help="Raw ds003478 BIDS root (default: ~/Desktop/ds003478)",
    )
    parser.add_argument(
        "--participants",
        type=Path,
        default=None,
        help="Correct participants.tsv (default: BIDS_ROOT/participants.tsv)",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path.home()
        / "Desktop"
        / "ds003478_temporal_persistence_strong_validation",
        help="New output directory; previous preprocessing is never read.",
    )
    parser.add_argument(
        "--phase",
        choices=("all", "inventory", "preprocess", "analyze"),
        default="all",
        help="all is the publication run; other phases support recovery/debugging.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=0,
        help="Parallel run workers; 0 chooses a memory-safe automatic value.",
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=5000,
        help="Sex-stratified permutations for the primary run-2 test.",
    )
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=None,
        help="Debug only: limit inventory to the first N subjects.",
    )
    parser.add_argument(
        "--skip-ica",
        action="store_true",
        help="Debug only; results are marked unsuitable for the manuscript.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute matching raw-run caches instead of resuming.",
    )
    return parser.parse_args(argv)


def resolve_config(arguments: argparse.Namespace) -> Config:
    bids_root = arguments.bids_root.expanduser().resolve()
    participants = (
        arguments.participants.expanduser().resolve()
        if arguments.participants is not None
        else bids_root / "participants.tsv"
    )
    output_root = arguments.output_root.expanduser().resolve()
    cpu_count = os.cpu_count() or 2
    if arguments.n_jobs == 0:
        # Each worker can briefly use several hundred MB; four is deliberately
        # conservative for typical laptops.
        n_jobs = max(1, min(4, cpu_count - 1))
    else:
        n_jobs = max(1, arguments.n_jobs)
    return Config(
        bids_root=str(bids_root),
        participants=str(participants),
        output_root=str(output_root),
        n_jobs=n_jobs,
        phase=arguments.phase,
        overwrite=bool(arguments.overwrite),
        skip_ica=bool(arguments.skip_ica),
        max_subjects=arguments.max_subjects,
        permutations=max(0, int(arguments.permutations)),
    )


def validate_inputs(config: Config) -> None:
    bids_root = Path(config.bids_root)
    participants = Path(config.participants)
    if not bids_root.is_dir():
        raise SystemExit(
            f"Raw BIDS root not found: {bids_root}\n"
            "Pass the folder containing sub-001, sub-002, ... with --bids-root."
        )
    if not participants.is_file():
        raise SystemExit(
            f"participants.tsv not found: {participants}\n"
            "Pass participants(11).tsv (or its renamed copy) with --participants."
        )
    if Path(config.output_root) == bids_root:
        raise SystemExit("Output root must differ from the raw BIDS root.")


def participant_audit_table(participants: Any) -> Any:
    import pandas as pd

    categories = [
        ("all_rows", pd.Series(True, index=participants.index)),
        ("invalid_record", participants["invalid_record"]),
        ("valid_record", ~participants["invalid_record"]),
        ("low_BDI_lt7", participants["symptom_group"].eq("low")),
        ("intermediate_BDI_7_to_12", participants["symptom_group"].eq("intermediate")),
        ("high_BDI_ge13", participants["symptom_group"].eq("high")),
        ("current_MDD", participants["scid_status"].eq("current_mdd")),
        ("past_MDD", participants["scid_status"].eq("past_mdd")),
        ("SCID_non_MDD", participants["scid_status"].eq("scid_non_mdd")),
        ("no_interview", participants["scid_status"].eq("no_interview")),
    ]
    return pd.DataFrame(
        [
            {
                "category": name,
                "n": int(mask.sum()),
                "participant_ids": ";".join(
                    participants.loc[mask, "participant_id"].astype(str)
                ),
            }
            for name, mask in categories
        ]
    )


def write_manifest(
    output_root: Path,
    config: Config,
    versions: dict[str, str],
    inventory: Any,
    preprocessing_qc: Any | None = None,
) -> None:
    script_path = Path(__file__).resolve()
    payload: dict[str, Any] = {
        "script_version": SCRIPT_VERSION,
        "analysis_hash": config.analysis_hash(),
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": [sys.executable, str(script_path), *sys.argv[1:]],
        "platform": {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "package_versions": versions,
        "config": dataclasses.asdict(config),
        "input_hashes": {
            "participants_tsv_sha256": sha256_file(Path(config.participants)),
            "script_sha256": sha256_file(script_path),
        },
        "inventory": {
            "n_runs": len(inventory),
            "n_participants": (
                int(inventory["participant_id"].nunique()) if len(inventory) else 0
            ),
        },
        "protocol_guards": {
            "old_preprocessed_outputs_used": False,
            "old_qc_csv_used": False,
            "group_blind_preprocessing": True,
            "representation_training": "low-BDI run 1 only",
            "confirmatory_test": "run 2 high BDI >=13 versus low BDI <7",
            "primary_outcome": PRIMARY_OUTCOME,
            "primary_representation": PRIMARY_REPRESENTATION,
            "primary_condition": PRIMARY_CONDITION,
            "primary_band": PRIMARY_BAND,
            "primary_test_two_sided": True,
        },
    }
    if preprocessing_qc is not None and len(preprocessing_qc):
        payload["preprocessing_flow"] = (
            preprocessing_qc["status"].value_counts(dropna=False).to_dict()
        )
    atomic_json(output_root / "01_analysis_manifest.json", payload)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    config = resolve_config(arguments)
    validate_inputs(config)
    output_root = Path(config.output_root)
    os.environ.setdefault("MPLCONFIGDIR", str(output_root / "matplotlib_cache"))
    versions = require_dependencies()
    logger = setup_logging(output_root)
    logger.info("Strong validation pipeline v%s", SCRIPT_VERSION)
    logger.info("Raw BIDS input: %s", config.bids_root)
    logger.info("Output: %s", config.output_root)
    logger.info("Analysis hash: %s", config.analysis_hash())
    if config.skip_ica:
        logger.warning("ICA IS DISABLED: this is a debug run, not a manuscript run")
    if config.max_subjects is not None:
        logger.warning("SUBJECT LIMIT IS ACTIVE: this is a debug run")

    participants = load_participants(Path(config.participants))
    audit = participant_audit_table(participants)
    save_csv(audit, output_root / "02_participant_metadata_audit.csv")
    inventory = inventory_runs(
        Path(config.bids_root), participants, config.max_subjects
    )
    if inventory.empty:
        raise SystemExit(
            "No task-Rest *_eeg.set files were found below the BIDS root."
        )
    if inventory.duplicated(["participant_id", "run"]).any():
        duplicates = inventory.loc[
            inventory.duplicated(["participant_id", "run"], keep=False),
            ["participant_id", "run", "set_path"],
        ]
        save_csv(duplicates, output_root / "03_duplicate_run_error.csv")
        raise SystemExit(
            "Duplicate participant/run EEG files found. See 03_duplicate_run_error.csv."
        )
    save_csv(inventory, output_root / "03_raw_EEG_inventory.csv")
    write_manifest(output_root, config, versions, inventory)
    logger.info(
        "Inventory: %d Rest runs from %d participant folders",
        len(inventory),
        inventory["participant_id"].nunique(),
    )
    if config.phase == "inventory":
        logger.info("Inventory phase complete")
        return 0

    valid_ids = set(
        participants.loc[~participants["invalid_record"], "participant_id"].astype(str)
    )
    process_inventory = inventory.loc[
        inventory["participant_id"].isin(valid_ids)
        & inventory["in_participants"]
        & inventory["set_exists"]
        & inventory["events_exists"]
    ].copy()
    if process_inventory.empty:
        raise SystemExit(
            "No valid participant/run has both a raw SET file and events.tsv. "
            "Inspect 03_raw_EEG_inventory.csv."
        )
    if config.phase in {"all", "preprocess"}:
        preprocessing_results = run_preprocessing(process_inventory, config, logger)
    else:
        preprocessing_results = load_cached_preprocessing(process_inventory, config)
        logger.info("Loaded %d matching preprocessing caches", len(preprocessing_results))

    import pandas as pd

    preprocessing_qc = pd.DataFrame(
        [flatten_preprocessing_result(result) for result in preprocessing_results]
    )
    save_csv(preprocessing_qc, output_root / "04_run_preprocessing_QC.csv")
    error_table = preprocessing_qc.loc[
        preprocessing_qc["status"].isin(["error", "excluded"])
    ].copy()
    save_csv(error_table, output_root / "05_preprocessing_exclusions_and_errors.csv")
    save_csv(
        preprocessing_window_table(preprocessing_results),
        output_root / "06_window_preprocessing_QC.csv",
    )
    write_manifest(output_root, config, versions, inventory, preprocessing_qc)
    if config.phase == "preprocess":
        logger.info("Preprocessing phase complete")
        return 0

    included_results = [
        result
        for result in preprocessing_results
        if result.get("status") == "included"
        and Path(result.get("cache_npz", "")).is_file()
    ]
    if len(included_results) < 12:
        raise SystemExit(
            f"Only {len(included_results)} included runs are available. "
            "Inspect 04_run_preprocessing_QC.csv and 05_preprocessing_exclusions_and_errors.csv."
        )
    represented_subjects = {
        row["participant_id"]
        for row in included_results
        if row["run"] == "01"
    }
    low_training_n = participants.loc[
        participants["participant_id"].isin(represented_subjects)
        & participants["symptom_group"].eq("low")
        & ~participants["invalid_record"],
        "participant_id",
    ].nunique()
    if low_training_n < 8:
        raise SystemExit(
            f"Only {low_training_n} low-BDI run-1 participants are available for "
            "frozen representation learning."
        )

    (
        window_metrics,
        run_metrics,
        pair_ranks,
        pca_loadings,
        basis_payload,
    ) = build_bases_and_metrics(
        included_results, participants, config, logger
    )
    save_csv(pair_ranks, output_root / "07_pair_selection_ranks.csv")
    save_csv(pca_loadings, output_root / "08_frozen_PCA_loadings.csv")
    atomic_json(output_root / "09_frozen_representation.json", basis_payload)
    save_csv(window_metrics, output_root / "10_window_temporal_metrics.csv")
    save_csv(run_metrics, output_root / "11_run_temporal_metrics.csv")

    analysis_table = make_analysis_table(
        run_metrics, participants, preprocessing_qc
    )
    save_csv(analysis_table, output_root / "12_complete_analysis_table.csv")
    (
        primary_models,
        dimensional_models,
        clinical_models,
        robustness_models,
        reliability,
        subject_metrics,
    ) = run_all_statistics(analysis_table, config)
    save_csv(subject_metrics, output_root / "13_subject_primary_metrics.csv")
    save_csv(
        primary_models, output_root / "14_primary_and_convergent_models.csv"
    )
    save_csv(
        dimensional_models,
        output_root / "15_dimensional_and_specificity_models.csv",
    )
    save_csv(
        clinical_models, output_root / "16_clinical_validation_models.csv"
    )
    save_csv(
        robustness_models, output_root / "17_robustness_and_components.csv"
    )
    save_csv(reliability, output_root / "18_run_reliability.csv")
    create_figures(
        analysis_table, primary_models, subject_metrics, output_root
    )
    write_report(
        output_root,
        config,
        inventory,
        participants,
        preprocessing_qc,
        analysis_table,
        primary_models,
        dimensional_models,
        clinical_models,
        robustness_models,
        reliability,
    )
    write_manuscript_methods(output_root, config)
    logger.info("Analysis complete")
    logger.info("Read first: %s", output_root / "19_STRONG_VALIDATION_REPORT.md")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted safely. Existing run caches can be resumed.", file=sys.stderr)
        raise SystemExit(130)
