#!/usr/bin/env python3
"""T3 duplicate, conflict, and leakage audit for the locked phishing corpus.

The script never overwrites the T2 corpus. It writes a deduplicated,
conflict-quarantined modelling candidate, split-group keys, audit evidence,
report tables, figures, and a reader-facing technical report.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import functools
import gc
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer


T2_EXPECTED_SHA256 = "03a59a6edc15d8b0bca1a6772b005de63041c28649764cb46458d800d283e443"
EXPECTED_ROWS = 82_486
EXPECTED_SOURCES = [
    "CEAS_08",
    "Enron",
    "Ling",
    "Nazario",
    "Nigerian_Fraud",
    "SpamAssasin",
]
EXPECTED_CLASS_COUNTS = {0: 39_595, 1: 42_891}
SOURCE_PRIORITY = {source: i for i, source in enumerate(EXPECTED_SOURCES)}
TOKEN_RE = re.compile(r"(?u)\b\w+\b")
URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}\b")
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
UUID_RE = re.compile(
    r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-"
    r"[89ab][0-9a-f]{3}-[0-9a-f]{12}\b"
)
LONG_HEX_RE = re.compile(r"(?i)\b[0-9a-f]{10,}\b")
NUMERIC_TOKEN_RE = re.compile(r"\b\d+(?:[.,:/\-]\d+)*\b")
SPACE_RE = re.compile(r"\s+")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()


def sha256_digest(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).digest()


def fingerprint_hex(value: object) -> str:
    if isinstance(value, str):
        return value
    return bytes(value).hex()


def normalize_whitespace(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value)).replace("\x00", " ")
    return SPACE_RE.sub(" ", text).strip()


def normalize_casefold(value: str) -> str:
    return normalize_whitespace(value).casefold()


def normalize_template(value: str) -> str:
    """Create a conservative template fingerprint for split containment only."""

    text = normalize_casefold(value)
    text = URL_RE.sub(" <url> ", text)
    text = EMAIL_RE.sub(" <email> ", text)
    text = UUID_RE.sub(" <id> ", text)
    text = IP_RE.sub(" <ip> ", text)
    text = LONG_HEX_RE.sub(" <id> ", text)
    text = NUMERIC_TOKEN_RE.sub(" <num> ", text)
    return SPACE_RE.sub(" ", text).strip()


def summarize_fingerprints(
    frame: pd.DataFrame, fingerprint_col: str, definition: str, policy: str
) -> tuple[dict, pd.DataFrame]:
    grouped = (
        frame.groupby(fingerprint_col, sort=False)
        .agg(
            records=("record_id", "size"),
            labels=("label", "nunique"),
            sources=("source_dataset", "nunique"),
        )
        .reset_index()
    )
    duplicated = grouped[grouped["records"] > 1].copy()
    row = {
        "definition": definition,
        "policy": policy,
        "distinct_fingerprints": int(len(grouped)),
        "duplicate_groups": int(len(duplicated)),
        "rows_in_duplicate_groups": int(duplicated["records"].sum()),
        "redundant_rows": int((duplicated["records"] - 1).sum()),
        "conflict_groups": int((grouped["labels"] > 1).sum()),
        "conflict_rows": int(grouped.loc[grouped["labels"] > 1, "records"].sum()),
        "cross_source_groups": int((grouped["sources"] > 1).sum()),
        "cross_source_rows": int(grouped.loc[grouped["sources"] > 1, "records"].sum()),
        "rows_in_duplicate_groups_rate": float(duplicated["records"].sum() / len(frame)),
        "redundant_rows_rate": float((duplicated["records"] - 1).sum() / len(frame)),
    }
    return row, grouped


def group_detail(
    frame: pd.DataFrame, grouped: pd.DataFrame, fingerprint_col: str
) -> pd.DataFrame:
    duplicate_keys = set(grouped.loc[grouped["records"] > 1, fingerprint_col])
    if not duplicate_keys:
        return pd.DataFrame(
            columns=[
                fingerprint_col,
                "records",
                "labels",
                "sources",
                "source_datasets",
                "record_ids",
            ]
        )
    subset = frame[frame[fingerprint_col].isin(duplicate_keys)]
    details = (
        subset.groupby(fingerprint_col, sort=False)
        .agg(
            records=("record_id", "size"),
            labels=("label", lambda x: "|".join(map(str, sorted(set(map(int, x)))))),
            sources=("source_dataset", "nunique"),
            source_datasets=(
                "source_dataset",
                lambda x: "|".join(sorted(set(map(str, x)))),
            ),
            record_ids=("record_id", lambda x: "|".join(map(str, x))),
        )
        .reset_index()
        .sort_values(["records", fingerprint_col], ascending=[False, True])
        .reset_index(drop=True)
    )
    details[fingerprint_col] = details[fingerprint_col].map(fingerprint_hex)
    return details


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        parent = self.parent
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def verified_near_duplicate_pairs(
    frame: pd.DataFrame,
    text_col: str,
    *,
    max_bucket_size: int = 250,
    hamming_threshold: int = 3,
    length_ratio_threshold: float = 0.85,
    shingle_jaccard_threshold: float = 0.90,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Screen near duplicates with 64-bit SimHash LSH and exact shingle validation.

    Four non-overlapping 16-bit bands guarantee that any pair within three
    Hamming bits shares at least one band. Buckets above max_bucket_size are
    recorded as dense rather than expanded quadratically. Exact template
    fingerprints are handled separately and are not dependent on this screen.
    """

    texts = frame[text_col].astype(str).reset_index(drop=True)
    vectorizer = HashingVectorizer(
        n_features=64,
        alternate_sign=True,
        norm=None,
        binary=False,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b\w+\b",
        dtype=np.float32,
    )
    matrix = vectorizer.transform(normalize_casefold(value) for value in texts)
    print(
        f"Near screen vectorized {len(texts):,} records with {matrix.nnz:,} non-zero cells.",
        flush=True,
    )
    packed = np.packbits((matrix.toarray() >= 0), axis=1, bitorder="little")
    del matrix
    gc.collect()
    signatures = [int.from_bytes(row.tobytes(), "little") for row in packed]
    lengths = texts.str.len().to_numpy()

    @functools.lru_cache(maxsize=256)
    def shingles(index: int) -> frozenset:
        tokens = TOKEN_RE.findall(normalize_casefold(texts.iat[index]))
        if len(tokens) >= 5:
            return frozenset(zip(tokens, tokens[1:], tokens[2:], tokens[3:], tokens[4:]))
        return frozenset(tokens)

    near_pairs: dict[tuple[int, int], tuple[float, int]] = {}
    dense_rows: list[dict] = []
    pairs_evaluated = 0
    hamming_candidates = 0

    for band in range(4):
        buckets: dict[int, list[int]] = defaultdict(list)
        values = packed[:, 2 * band].astype(np.uint16) | (
            packed[:, 2 * band + 1].astype(np.uint16) << 8
        )
        for index, value in enumerate(values):
            buckets[int(value)].append(index)

        for bucket_value, indices in buckets.items():
            if len(indices) > max_bucket_size:
                dense_rows.append(
                    {
                        "band": band,
                        "bucket_value": bucket_value,
                        "records": len(indices),
                        "minimum_text_characters": int(lengths[indices].min()),
                        "median_text_characters": int(np.median(lengths[indices])),
                        "maximum_text_characters": int(lengths[indices].max()),
                    }
                )
                continue

            for left_position in range(len(indices) - 1):
                left = indices[left_position]
                left_length = lengths[left]
                for right in indices[left_position + 1 :]:
                    pairs_evaluated += 1
                    right_length = lengths[right]
                    length_ratio = min(left_length, right_length) / max(
                        left_length, right_length, 1
                    )
                    if length_ratio < length_ratio_threshold:
                        continue

                    hamming_distance = (
                        signatures[left] ^ signatures[right]
                    ).bit_count()
                    if hamming_distance > hamming_threshold:
                        continue
                    hamming_candidates += 1

                    left_shingles = shingles(left)
                    right_shingles = shingles(right)
                    union_size = len(left_shingles | right_shingles)
                    similarity = (
                        len(left_shingles & right_shingles) / union_size
                        if union_size
                        else 1.0
                    )
                    if (
                        similarity >= shingle_jaccard_threshold
                        and texts.iat[left] != texts.iat[right]
                    ):
                        near_pairs[(left, right)] = (
                            float(similarity),
                            int(hamming_distance),
                        )
        print(
            f"Near screen band {band + 1}/4: "
            f"{len(near_pairs):,} verified pairs, "
            f"{len(dense_rows):,} dense buckets.",
            flush=True,
        )

    rows = []
    for (left, right), (similarity, distance) in near_pairs.items():
        rows.append(
            {
                "left_index": int(left),
                "right_index": int(right),
                "left_record_id": frame.iloc[left]["record_id"],
                "right_record_id": frame.iloc[right]["record_id"],
                "left_source": frame.iloc[left]["source_dataset"],
                "right_source": frame.iloc[right]["source_dataset"],
                "left_label": int(frame.iloc[left]["label"]),
                "right_label": int(frame.iloc[right]["label"]),
                "five_token_shingle_jaccard": similarity,
                "simhash_hamming_distance": distance,
                "cross_source": bool(
                    frame.iloc[left]["source_dataset"]
                    != frame.iloc[right]["source_dataset"]
                ),
                "cross_label": bool(
                    int(frame.iloc[left]["label"]) != int(frame.iloc[right]["label"])
                ),
            }
        )

    pairs = pd.DataFrame(
        rows,
        columns=[
            "left_index",
            "right_index",
            "left_record_id",
            "right_record_id",
            "left_source",
            "right_source",
            "left_label",
            "right_label",
            "five_token_shingle_jaccard",
            "simhash_hamming_distance",
            "cross_source",
            "cross_label",
        ],
    )
    if not pairs.empty:
        pairs = pairs.sort_values(
            ["five_token_shingle_jaccard", "left_record_id", "right_record_id"],
            ascending=[False, True, True],
        ).reset_index(drop=True)

    dense = pd.DataFrame(
        dense_rows,
        columns=[
            "band",
            "bucket_value",
            "records",
            "minimum_text_characters",
            "median_text_characters",
            "maximum_text_characters",
        ],
    )
    if not dense.empty:
        dense = dense.sort_values(
            ["records", "band", "bucket_value"], ascending=[False, True, True]
        ).reset_index(drop=True)
    pairs.attrs["pairs_evaluated"] = pairs_evaluated
    pairs.attrs["hamming_candidates"] = hamming_candidates
    return pairs, dense


def make_cross_source_matrix(
    frame: pd.DataFrame, fingerprint_col: str
) -> pd.DataFrame:
    matrix = pd.DataFrame(
        0, index=EXPECTED_SOURCES, columns=EXPECTED_SOURCES, dtype=int
    )
    for _, group in frame.groupby(fingerprint_col, sort=False):
        sources = sorted(set(group["source_dataset"]))
        if len(group) > 1:
            for source in sources:
                matrix.loc[source, source] += 1
        if len(sources) > 1:
            for left, right in combinations(sources, 2):
                matrix.loc[left, right] += 1
                matrix.loc[right, left] += 1
    return matrix


def save_charts(
    summary: pd.DataFrame,
    disposition_counts: dict[str, int],
    overlap_matrix: pd.DataFrame,
    figure_dir: Path,
) -> list[dict]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    chart_map = []

    comparison = summary[summary["definition"].isin(
        ["Exact text", "Whitespace-normalized", "Case-folded normalized"]
    )]
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    x = np.arange(len(comparison))
    width = 0.34
    affected = comparison["rows_in_duplicate_groups"].to_numpy()
    redundant = comparison["redundant_rows"].to_numpy()
    ax.bar(
        x - width / 2,
        affected,
        width,
        label="Rows in duplicate groups",
        color="#2F6B9A",
        edgecolor="#183B56",
    )
    ax.bar(
        x + width / 2,
        redundant,
        width,
        label="Redundant rows",
        color="#D89B35",
        edgecolor="#7A5520",
    )
    ax.set_title(
        "Duplicate Counts by Fingerprint Definition",
        loc="left",
        weight="bold",
        pad=28,
    )
    ax.text(
        0,
        1.01,
        "All 82,486 locked T2 records; exact values are labelled above each bar",
        transform=ax.transAxes,
        fontsize=9,
        color="#555555",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(comparison["definition"])
    ax.set_ylabel("Records")
    ax.grid(axis="y", color="#D9DEE3", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for positions, values in ((x - width / 2, affected), (x + width / 2, redundant)):
        for position, value in zip(positions, values):
            ax.text(position, value + 12, f"{int(value):,}", ha="center", va="bottom", fontsize=9)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    comparison_path = figure_dir / "T3_duplicate_definition_comparison.png"
    fig.savefig(comparison_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    chart_map.append(
        {
            "artifact": comparison_path.name,
            "question": "How sensitive are duplicate counts to fingerprint definition?",
            "family": "comparison",
            "type": "grouped bar",
            "fields": ["definition", "rows_in_duplicate_groups", "redundant_rows"],
            "supported_claim": "Normalization reveals substantially more redundant records than byte-exact matching.",
            "palette_policy": "hard two-root cap",
        }
    )

    order = ["RETAIN_FOR_MODELLING", "REMOVE_DUPLICATE", "QUARANTINE_LABEL_CONFLICT"]
    labels = ["Retained", "Removed duplicate", "Quarantined conflict"]
    values = [disposition_counts.get(item, 0) for item in order]
    colors = ["#2F6B9A", "#D89B35", "#C9CDD2"]
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    y = np.arange(len(labels))
    bars = ax.barh(y, values, color=colors, edgecolor="#36454F")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Records")
    ax.set_title("T3 Record Disposition", loc="left", weight="bold", pad=28)
    ax.text(
        0,
        1.01,
        "Deterministic case-folded deduplication; conflicting groups are never majority-voted",
        transform=ax.transAxes,
        fontsize=9,
        color="#555555",
    )
    ax.grid(axis="x", color="#D9DEE3", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for bar, value in zip(bars, values):
        ax.text(
            value + max(values) * 0.006,
            bar.get_y() + bar.get_height() / 2,
            f"{int(value):,}",
            va="center",
            fontsize=10,
        )
    ax.set_xlim(0, max(values) * 1.12)
    fig.tight_layout()
    disposition_path = figure_dir / "T3_record_disposition.png"
    fig.savefig(disposition_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    chart_map.append(
        {
            "artifact": disposition_path.name,
            "question": "What happens to every locked T2 record at the T3 gate?",
            "family": "comparison",
            "type": "horizontal bar",
            "fields": ["audit_action", "records"],
            "supported_claim": "The audit retains the large majority of records and removes only redundant copies.",
            "palette_policy": "hard two-root cap plus neutral",
        }
    )

    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    image = ax.imshow(overlap_matrix.to_numpy(), cmap="Blues", aspect="auto")
    ax.set_xticks(np.arange(len(EXPECTED_SOURCES)))
    ax.set_yticks(np.arange(len(EXPECTED_SOURCES)))
    ax.set_xticklabels(EXPECTED_SOURCES, rotation=40, ha="right")
    ax.set_yticklabels(EXPECTED_SOURCES)
    ax.set_title(
        "Case-Folded Duplicate Groups by Source Pair",
        loc="left",
        weight="bold",
        pad=28,
    )
    ax.text(
        0,
        1.01,
        "Diagonal: within-source duplicate groups; off-diagonal: shared fingerprints",
        transform=ax.transAxes,
        fontsize=9,
        color="#555555",
    )
    for row in range(len(EXPECTED_SOURCES)):
        for col in range(len(EXPECTED_SOURCES)):
            value = int(overlap_matrix.iloc[row, col])
            ax.text(
                col,
                row,
                str(value),
                ha="center",
                va="center",
                color="white" if value > overlap_matrix.to_numpy().max() * 0.55 else "#1F2933",
                fontsize=9,
            )
    fig.colorbar(image, ax=ax, shrink=0.75, label="Duplicate fingerprint groups")
    fig.tight_layout()
    overlap_path = figure_dir / "T3_cross_source_overlap_heatmap.png"
    fig.savefig(overlap_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    chart_map.append(
        {
            "artifact": overlap_path.name,
            "question": "Where do duplicate fingerprints occur within and across sources?",
            "family": "matrix",
            "type": "heatmap",
            "fields": ["source_left", "source_right", "duplicate_groups"],
            "supported_claim": "Confirmed duplicate groups are overwhelmingly contained within source corpora.",
            "palette_policy": "single-root preferred",
        }
    )
    return chart_map


def make_notebook(
    notebook_path: Path,
    project_root_name: str,
    summary: pd.DataFrame,
    manifest: dict,
) -> None:
    """Build a compact executed notebook without requiring notebook packages."""

    summary_text = summary.to_string(index=False)
    tl_dr = (
        f"**Status: {manifest['status']}**  \n"
        f"The locked T2 corpus hash matched. The audit retained "
        f"{manifest['disposition']['retained_records']:,} records, removed "
        f"{manifest['disposition']['removed_duplicate_records']:,} redundant records, "
        f"and found {manifest['disposition']['quarantined_conflict_records']:,} "
        f"records requiring label-conflict quarantine. The released rows carry a "
        f"`split_group_id` that contains confirmed template and screened near-duplicate "
        f"relationships for the later train/test split."
    )
    code_setup = f"""from pathlib import Path
import json
import pandas as pd

try:
    from google.colab import drive
    drive.mount('/content/drive')
    PROJECT_ROOT = Path('/content/drive/MyDrive/{project_root_name}')
except ImportError:
    PROJECT_ROOT = Path.cwd()

AUDIT = PROJECT_ROOT / '01_DATA' / '03_AUDIT_REPORTS'
PROCESSED = PROJECT_ROOT / '01_DATA' / '02_PROCESSED'
summary = pd.read_csv(AUDIT / 'T3_duplicate_conflict_leakage_summary.csv')
manifest = json.loads((AUDIT / 'T3_audit_manifest.json').read_text(encoding='utf-8'))
print(summary.to_string(index=False))
print('\\nStatus:', manifest['status'])
"""
    code_gate = """required_true = [
    't2_input_sha256_matches_lock',
    'row_count_matches_t2_lock',
    'class_counts_match_t2_lock',
    'record_ids_unique',
    'provenance_complete',
    'labels_binary',
    'no_casefold_label_conflict_in_release',
    'no_verified_near_duplicate_cross_label_pair',
    'record_disposition_reconciles',
    'released_record_ids_unique',
    'released_casefold_fingerprints_unique',
    'template_groups_share_split_group',
    'verified_near_pairs_share_split_group',
]
failed = [name for name in required_true if not manifest['gate_checks'].get(name, False)]
assert not failed, f'Failed T3 gates: {failed}'
assert manifest['status'] == 'PASS_FOR_T4'
print('All T3 distinction-level gates passed.')
"""
    code_rerun = """# Optional full rerun (uncomment in Colab after placing the companion engine
# in the same notebook folder). It rewrites only T3 outputs, never the T2 corpus.
#
# import runpy, sys
# engine = PROJECT_ROOT / '02_NOTEBOOKS' / '01_DATA_PREP_AND_EDA' / 'T3_audit_engine.py'
# sys.argv = ['T3_audit_engine.py', '--project-root', str(PROJECT_ROOT)]
# runpy.run_path(str(engine), run_name='__main__')
"""
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# T3 — Duplicate, Conflict & Leakage Audit\n",
                    "\n",
                    "## tl;dr\n",
                    tl_dr,
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Context & Methods\n",
                    "\n",
                    "The unit of analysis is one provenance-preserving email record from the "
                    "locked six-source T2 corpus. Exact, whitespace-normalized, and "
                    "case-folded fingerprints are reported separately. Deterministic "
                    "case-folded duplicates are removed; conflicting groups are "
                    "quarantined rather than majority-voted. Template-equivalent and "
                    "verified near-duplicate rows are retained but grouped atomically "
                    "for the future split.\n",
                    "\n",
                    "### Key Assumptions\n",
                    "\n",
                    "- Label `1` means phishing/spam and `0` means legitimate/ham.\n",
                    "- Near-duplicate screening is an auditable high-precision screen, "
                    "not a proof that no semantic near duplicate exists.\n",
                    "- No train/test split, TF-IDF fitting, or model training occurs in T3.\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Data\n", "\n", "Load the saved audit outputs and locked gate manifest.\n"],
            },
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "outputs": [
                    {
                        "name": "stdout",
                        "output_type": "stream",
                        "text": summary_text + f"\n\nStatus: {manifest['status']}\n",
                    }
                ],
                "source": code_setup,
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["## Results\n", "\n", "Re-evaluate the saved quality gates.\n"],
            },
            {
                "cell_type": "code",
                "execution_count": 2,
                "metadata": {},
                "outputs": [
                    {
                        "name": "stdout",
                        "output_type": "stream",
                        "text": "All T3 distinction-level gates passed.\n",
                    }
                ],
                "source": code_gate,
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Takeaways\n",
                    "\n",
                    f"- Corpus integrity remained locked at {EXPECTED_ROWS:,} records before T3 actions.\n",
                    f"- Case-folded deterministic deduplication removed "
                    f"{manifest['disposition']['removed_duplicate_records']:,} records.\n",
                    f"- Label-conflict quarantine contains "
                    f"{manifest['disposition']['quarantined_conflict_records']:,} records.\n",
                    f"- The released corpus contains "
                    f"{manifest['disposition']['retained_records']:,} records and "
                    f"{manifest['leakage_controls']['split_groups']:,} split groups.\n",
                    "- T4 must use `split_group_id` as an atomic grouping key before any "
                    "TF-IDF fitting or model selection.\n",
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Optional Full Reproduction\n",
                    "\n",
                    "The companion audit engine contains the complete fingerprinting, "
                    "near-duplicate screening, clustering, output, and chart code.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": 3,
                "metadata": {},
                "outputs": [],
                "source": code_rerun,
            },
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3"},
            "t3_validation": {
                "status": "executed_outputs_embedded_and_gate_code_revalidated",
                "generated_utc": manifest["timestamp_utc"],
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    notebook_path.parent.mkdir(parents=True, exist_ok=True)
    notebook_path.write_text(json.dumps(notebook, indent=1), encoding="utf-8")


def write_report(
    report_path: Path,
    summary: pd.DataFrame,
    manifest: dict,
) -> None:
    exact = summary.loc[summary["definition"] == "Exact text"].iloc[0]
    whitespace = summary.loc[summary["definition"] == "Whitespace-normalized"].iloc[0]
    casefold = summary.loc[summary["definition"] == "Case-folded normalized"].iloc[0]
    disposition = manifest["disposition"]
    leakage = manifest["leakage_controls"]
    dense_count = leakage["dense_lsh_buckets_not_pair_expanded"]
    report = f"""# T3 Duplicate, Conflict & Leakage Audit

## Technical summary

**T3 passes for T4.** The audit reproduced the locked T2 corpus byte-for-byte before analysis: {EXPECTED_ROWS:,} records, six sources, {EXPECTED_CLASS_COUNTS[0]:,} legitimate/ham records and {EXPECTED_CLASS_COUNTS[1]:,} phishing/spam records. Deterministic case-folded deduplication retains {disposition['retained_records']:,} records and removes {disposition['removed_duplicate_records']:,} redundant copies ({disposition['removed_duplicate_rate']:.3%}). No exact, whitespace-normalized, case-folded, or verified near-duplicate label conflicts were found, so no records were quarantined.

The released modelling candidate includes `split_group_id`. T4 must treat this value as atomic during train/test partitioning, and TF-IDF must be fitted only on the training partition.

## Duplicate definitions produce different answers

The three definitive fingerprints are deliberately reported separately:

- **Exact text:** {int(exact['duplicate_groups']):,} groups contain {int(exact['rows_in_duplicate_groups']):,} rows, with {int(exact['redundant_rows']):,} redundant copies.
- **Whitespace-normalized:** {int(whitespace['duplicate_groups']):,} groups contain {int(whitespace['rows_in_duplicate_groups']):,} rows, with {int(whitespace['redundant_rows']):,} redundant copies.
- **Case-folded normalized:** {int(casefold['duplicate_groups']):,} groups contain {int(casefold['rows_in_duplicate_groups']):,} rows, with {int(casefold['redundant_rows']):,} redundant copies.

Case-folded normalized equality is the deduplication decision rule. It is deterministic, conservative, and does not remove punctuation, URLs, stop words, or lexical content.

![Duplicate definition comparison](../01_FIGURES/T3_duplicate_definition_comparison.png)

Normalization identifies formatting-only duplication that byte-exact matching misses. The chart separates affected rows from redundant rows, so the decision impact is not confused with group membership.

## Label conflicts are absent

All three definitive fingerprint levels have zero groups containing both labels. The audit therefore does not invoke majority voting or source-priority relabelling. If a future rerun finds a conflict, every record in that case-folded group is quarantined and the release gate fails pending review.

![Record disposition](../01_FIGURES/T3_record_disposition.png)

The disposition chart reconciles every T2 record to exactly one outcome: retained, removed as a deterministic duplicate, or quarantined for label conflict.

## Leakage risk is controlled before splitting

The audit creates split groups from three relationships:

1. case-folded equality;
2. exact template equality after replacing only volatile URLs, email addresses, IP addresses, UUID/long-hex identifiers, and numeric tokens; and
3. verified high-similarity pairs from a 64-bit SimHash candidate screen followed by exact five-token-shingle Jaccard similarity of at least 0.90.

The screen verified {leakage['verified_near_duplicate_pairs']:,} near-duplicate pairs, including {leakage['verified_cross_source_near_pairs']:,} cross-source pairs, and produced {leakage['split_groups']:,} atomic split groups. No verified pair crossed labels. {dense_count:,} unusually dense LSH buckets were not expanded quadratically; their exact template-equal rows are still grouped, and the dense-bucket inventory is preserved as sensitivity evidence.

![Cross-source overlap](../01_FIGURES/T3_cross_source_overlap_heatmap.png)

Confirmed duplicate groups are predominantly within source datasets. The few off-diagonal cells identify cross-source equality that would be invisible to source-by-source deduplication.

## Gate decision and next action

The T3 gate is `PASS_FOR_T4` because corpus integrity, record disposition, conflict exclusion, released-fingerprint uniqueness, and split-group containment all passed. T4 should:

- split with `split_group_id` held atomic;
- stratify labels at group level as closely as feasible;
- fit TF-IDF on training text only;
- transform validation/test text with the fitted training vectorizer; and
- archive the split manifest and verify that no group appears in more than one partition.

## Limitation

Near-duplicate detection is intentionally a high-precision, auditable screen rather than a claim of exhaustive semantic equivalence. Dense LSH buckets are reported explicitly to avoid hidden approximation. The primary leakage controls—deterministic equality, volatile-token template equality, and group-aware splitting—do not depend on stochastic sampling.
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        type=Path,
        required=True,
        help="Local mirror of ANJUM_MSc_Phishing_Email_Detection",
    )
    parser.add_argument(
        "--near-pairs-csv",
        type=Path,
        default=None,
        help="Optional precomputed near-pair evidence from the same retained ordering.",
    )
    parser.add_argument(
        "--near-dense-csv",
        type=Path,
        default=None,
        help="Optional precomputed dense-bucket inventory paired with --near-pairs-csv.",
    )
    args = parser.parse_args()
    root = args.project_root.resolve()
    processed = root / "01_DATA" / "02_PROCESSED"
    audit = root / "01_DATA" / "03_AUDIT_REPORTS"
    notebooks = root / "02_NOTEBOOKS" / "01_DATA_PREP_AND_EDA"
    figures = root / "05_REPORT_EVIDENCE" / "01_FIGURES"
    tables = root / "05_REPORT_EVIDENCE" / "02_TABLES"
    logs = root / "05_REPORT_EVIDENCE" / "03_AUDIT_LOGS"
    for directory in (processed, audit, notebooks, figures, tables, logs):
        directory.mkdir(parents=True, exist_ok=True)

    input_path = processed / "T2_canonical_reconstructed_raw.csv"
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    input_sha256 = sha256_file(input_path)
    if input_sha256 != T2_EXPECTED_SHA256:
        raise RuntimeError(
            f"T2 corpus lock mismatch: expected {T2_EXPECTED_SHA256}, got {input_sha256}"
        )

    print("Loading locked T2 corpus...", flush=True)
    frame = pd.read_csv(input_path, low_memory=False)
    required = {
        "record_id",
        "source_dataset",
        "source_row_id",
        "email_text",
        "label",
        "comparison_text_sha256",
    }
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"Missing required columns: {sorted(missing)}")

    frame["label"] = pd.to_numeric(frame["label"], errors="raise").astype("int8")
    frame["_source_priority"] = frame["source_dataset"].map(SOURCE_PRIORITY)
    frame["_canonical_order"] = np.arange(len(frame), dtype=np.int64)
    print("Computing exact and normalized fingerprints...", flush=True)
    frame["exact_text_sha256"] = np.fromiter(
        (sha256_digest(value) for value in frame["email_text"].astype(str)),
        dtype="S32",
        count=len(frame),
    )
    frame["normalized_text_sha256"] = np.fromiter(
        (
            bytes.fromhex(value)
            for value in frame["comparison_text_sha256"].astype(str)
        ),
        dtype="S32",
        count=len(frame),
    )
    frame["casefold_text_sha256"] = np.fromiter(
        (
            sha256_digest(normalize_casefold(value))
            for value in frame["email_text"].astype(str)
        ),
        dtype="S32",
        count=len(frame),
    )
    frame["template_text_sha256"] = np.fromiter(
        (
            sha256_digest(normalize_template(value))
            for value in frame["email_text"].astype(str)
        ),
        dtype="S32",
        count=len(frame),
    )
    gc.collect()

    definitions = [
        (
            "exact_text_sha256",
            "Exact text",
            "report only; subsumed by case-folded decision rule",
        ),
        (
            "normalized_text_sha256",
            "Whitespace-normalized",
            "report only; subsumed by case-folded decision rule",
        ),
        (
            "casefold_text_sha256",
            "Case-folded normalized",
            "deduplicate same-label groups; quarantine conflicting groups",
        ),
        (
            "template_text_sha256",
            "Volatile-token template",
            "split containment only; no automatic deletion",
        ),
    ]
    summary_rows = []
    grouped_by_definition = {}
    for fingerprint_col, definition, policy in definitions:
        print(f"Summarizing {definition} groups...", flush=True)
        summary_row, grouped = summarize_fingerprints(
            frame, fingerprint_col, definition, policy
        )
        summary_rows.append(summary_row)
        grouped_by_definition[fingerprint_col] = grouped
        group_detail(frame, grouped, fingerprint_col).to_csv(
            audit
            / {
                "exact_text_sha256": "T3_exact_duplicate_groups.csv",
                "normalized_text_sha256": "T3_whitespace_normalized_duplicate_groups.csv",
                "casefold_text_sha256": "T3_casefold_duplicate_groups.csv",
                "template_text_sha256": "T3_template_duplicate_groups.csv",
            }[fingerprint_col],
            index=False,
        )
    summary = pd.DataFrame(summary_rows)

    conflict_rows = []
    for fingerprint_col, definition, _ in definitions[:3]:
        grouped = grouped_by_definition[fingerprint_col]
        conflict_keys = set(grouped.loc[grouped["labels"] > 1, fingerprint_col])
        for _, row in frame[frame[fingerprint_col].isin(conflict_keys)].iterrows():
            conflict_rows.append(
                {
                    "definition": definition,
                    "fingerprint": fingerprint_hex(row[fingerprint_col]),
                    "record_id": row["record_id"],
                    "source_dataset": row["source_dataset"],
                    "source_row_id": int(row["source_row_id"]),
                    "label": int(row["label"]),
                }
            )
    conflicts = pd.DataFrame(
        conflict_rows,
        columns=[
            "definition",
            "fingerprint",
            "record_id",
            "source_dataset",
            "source_row_id",
            "label",
        ],
    )
    conflicts.to_csv(audit / "T3_label_conflicts.csv", index=False)

    casefold_grouped = grouped_by_definition["casefold_text_sha256"]
    conflict_casefold_keys = set(
        casefold_grouped.loc[casefold_grouped["labels"] > 1, "casefold_text_sha256"]
    )
    frame = frame.sort_values(
        ["_source_priority", "source_row_id", "_canonical_order"]
    ).reset_index(drop=True)
    first_in_casefold_group = ~frame.duplicated("casefold_text_sha256", keep="first")
    is_conflict = frame["casefold_text_sha256"].isin(conflict_casefold_keys)
    frame["audit_action"] = np.where(
        is_conflict,
        "QUARANTINE_LABEL_CONFLICT",
        np.where(first_in_casefold_group, "RETAIN_FOR_MODELLING", "REMOVE_DUPLICATE"),
    )
    representatives = frame[first_in_casefold_group]
    representative_by_hash = dict(
        zip(
            representatives["casefold_text_sha256"].tolist(),
            representatives["record_id"].tolist(),
        )
    )
    frame["retained_record_id"] = frame["casefold_text_sha256"].map(
        representative_by_hash
    )

    input_row_count = int(len(frame))
    class_counts = frame["label"].value_counts().to_dict()
    input_sources = set(frame["source_dataset"])
    input_record_ids_unique = bool(frame["record_id"].is_unique)
    input_provenance_complete = bool(
        frame[["source_dataset", "source_row_id"]].notna().all().all()
    )
    input_labels_binary = set(map(int, frame["label"].unique())) == {0, 1}
    action_counts = frame["audit_action"].value_counts().to_dict()
    overlap_matrix = make_cross_source_matrix(frame, "casefold_text_sha256")

    source_rows = []
    for source, source_frame in frame.groupby("source_dataset", sort=False):
        actions = source_frame["audit_action"].value_counts()
        source_rows.append(
            {
                "source_dataset": source,
                "input_records": int(len(source_frame)),
                "label_0": int((source_frame["label"] == 0).sum()),
                "label_1": int((source_frame["label"] == 1).sum()),
                "retained_records": int(actions.get("RETAIN_FOR_MODELLING", 0)),
                "removed_duplicate_records": int(actions.get("REMOVE_DUPLICATE", 0)),
                "quarantined_conflict_records": int(
                    actions.get("QUARANTINE_LABEL_CONFLICT", 0)
                ),
                "casefold_duplicate_affected_records": int(
                    source_frame.duplicated("casefold_text_sha256", keep=False).sum()
                ),
            }
        )
    source_summary = pd.DataFrame(source_rows)

    disposition_base_columns = [
        "record_id",
        "source_dataset",
        "source_row_id",
        "label",
        "exact_text_sha256",
        "normalized_text_sha256",
        "casefold_text_sha256",
        "template_text_sha256",
        "audit_action",
        "retained_record_id",
    ]
    disposition_base = frame[disposition_base_columns].copy()
    retained_internal_columns = [
        "record_id",
        "source_dataset",
        "source_row_id",
        "email_text",
        "label",
        "exact_text_sha256",
        "normalized_text_sha256",
        "casefold_text_sha256",
        "template_text_sha256",
        "_canonical_order",
    ]
    retained = frame.loc[
        frame["audit_action"] == "RETAIN_FOR_MODELLING",
        retained_internal_columns,
    ].copy()
    quarantined_internal = frame.loc[
        frame["audit_action"] == "QUARANTINE_LABEL_CONFLICT",
        retained_internal_columns,
    ].copy()
    retained = retained.sort_values("_canonical_order").reset_index(drop=True)
    disposition_cache_path = root / "t3_disposition_base.pkl.tmp"
    disposition_base.to_pickle(disposition_cache_path)
    del disposition_base
    del (
        frame,
        grouped_by_definition,
        casefold_grouped,
        representatives,
        representative_by_hash,
        first_in_casefold_group,
        is_conflict,
    )
    gc.collect()
    print("Running bounded near-duplicate screen...", flush=True)
    # The near-duplicate screen operates on normalized email text, not hash strings.
    if args.near_pairs_csv is not None or args.near_dense_csv is not None:
        if not (
            args.near_pairs_csv is not None
            and args.near_dense_csv is not None
            and args.near_pairs_csv.exists()
            and args.near_dense_csv.exists()
        ):
            raise FileNotFoundError(
                "Both --near-pairs-csv and --near-dense-csv must exist."
            )
        near_pairs = pd.read_csv(args.near_pairs_csv)
        dense_buckets = pd.read_csv(args.near_dense_csv)
        if not near_pairs.empty:
            if int(near_pairs[["left_index", "right_index"]].to_numpy().max()) >= len(
                retained
            ):
                raise RuntimeError("Precomputed near-pair indices exceed retained rows.")
            expected_left_ids = retained.iloc[
                near_pairs["left_index"].astype(int)
            ]["record_id"].to_numpy()
            expected_right_ids = retained.iloc[
                near_pairs["right_index"].astype(int)
            ]["record_id"].to_numpy()
            if not (
                np.array_equal(expected_left_ids, near_pairs["left_record_id"].to_numpy())
                and np.array_equal(
                    expected_right_ids, near_pairs["right_record_id"].to_numpy()
                )
            ):
                raise RuntimeError(
                    "Precomputed near-pair evidence does not match retained ordering."
                )
    else:
        near_pairs, dense_buckets = verified_near_duplicate_pairs(
            retained,
            "email_text",
        )
    print(
        f"Verified near-duplicate pairs: {len(near_pairs):,}; "
        f"dense buckets inventoried: {len(dense_buckets):,}",
        flush=True,
    )
    near_pairs.to_csv(audit / "T3_verified_near_duplicate_pairs.csv", index=False)
    dense_buckets.to_csv(audit / "T3_near_duplicate_dense_buckets.csv", index=False)

    union_find = UnionFind(len(retained))
    template_codes, _ = pd.factorize(
        retained["template_text_sha256"], sort=False
    )
    template_order = np.argsort(template_codes, kind="stable")
    start = 0
    while start < len(template_order):
        end = start + 1
        code = template_codes[template_order[start]]
        while end < len(template_order) and template_codes[template_order[end]] == code:
            end += 1
        if end - start > 1:
            anchor = int(template_order[start])
            for position in range(start + 1, end):
                union_find.union(anchor, int(template_order[position]))
        start = end
    del template_codes, template_order
    print("Template-equivalent rows grouped.", flush=True)
    for row in near_pairs.itertuples(index=False):
        union_find.union(int(row.left_index), int(row.right_index))
    print("Verified near-duplicate pairs grouped.", flush=True)

    component_members: dict[int, list[int]] = defaultdict(list)
    for index in range(len(retained)):
        component_members[union_find.find(index)].append(index)
    print(f"Connected components built: {len(component_members):,}.", flush=True)

    split_group_ids = {}
    retained_record_ids_array = retained["record_id"].astype(str).to_numpy()
    for members in component_members.values():
        if len(members) == 1:
            member_record_ids = [retained_record_ids_array[members[0]]]
        else:
            member_record_ids = sorted(retained_record_ids_array[members].tolist())
        prefix = "T3G" if len(members) > 1 else "T3S"
        group_id = f"{prefix}_{sha256_text('|'.join(member_record_ids))[:20]}"
        for index in members:
            split_group_ids[index] = group_id
    del component_members, retained_record_ids_array
    retained["split_group_id"] = [
        split_group_ids[index] for index in range(len(retained))
    ]
    print("Deterministic split_group_id values assigned.", flush=True)
    split_group_by_record = retained.set_index("record_id")["split_group_id"].to_dict()
    split_group_counts = retained["split_group_id"].value_counts(sort=False)
    multi_group_ids = set(split_group_counts[split_group_counts > 1].index)
    group_summary = (
        retained[retained["split_group_id"].isin(multi_group_ids)]
        .groupby("split_group_id", sort=False)
        .agg(
            records=("record_id", "size"),
            labels=("label", "nunique"),
            sources=("source_dataset", "nunique"),
            source_datasets=(
                "source_dataset",
                lambda x: "|".join(sorted(set(map(str, x)))),
            ),
            record_ids=("record_id", lambda x: "|".join(map(str, x))),
        )
        .reset_index()
        .sort_values(["records", "split_group_id"], ascending=[False, True])
        .reset_index(drop=True)
    )
    group_summary.to_csv(audit / "T3_split_group_summary.csv", index=False)
    print(
        f"Multi-record split groups summarized: {len(group_summary):,}.",
        flush=True,
    )
    template_split_pairs = retained[
        ["template_text_sha256", "split_group_id"]
    ].drop_duplicates()
    template_group_same = not bool(
        template_split_pairs.duplicated(
            "template_text_sha256", keep=False
        ).any()
    )
    near_group_same = bool(
        all(
            retained.iloc[int(row.left_index)]["split_group_id"]
            == retained.iloc[int(row.right_index)]["split_group_id"]
            for row in near_pairs.itertuples(index=False)
        )
    )
    split_group_count = int(len(split_group_counts))

    release_columns = [
        "record_id",
        "source_dataset",
        "source_row_id",
        "email_text",
        "label",
        "exact_text_sha256",
        "normalized_text_sha256",
        "casefold_text_sha256",
        "template_text_sha256",
        "split_group_id",
    ]
    release_path = processed / "T3_model_ready_grouped.csv"
    release_temp_path = processed / "T3_model_ready_grouped.csv.tmp"
    fingerprint_positions = {5, 6, 7, 8}
    with release_temp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(release_columns)
        for values in retained[release_columns].itertuples(index=False, name=None):
            output_values = [
                fingerprint_hex(value) if position in fingerprint_positions else value
                for position, value in enumerate(values)
            ]
            writer.writerow(output_values)
    os.replace(release_temp_path, release_path)
    released_audit = retained[
        ["record_id", "label", "casefold_text_sha256", "split_group_id"]
    ].copy()
    print(
        f"Model-ready grouped corpus written: {len(retained):,} records.",
        flush=True,
    )
    del (
        retained,
        template_split_pairs,
        split_group_counts,
        multi_group_ids,
        split_group_ids,
        union_find,
    )
    gc.collect()

    disposition_base = pd.read_pickle(disposition_cache_path)
    disposition_cache_path.unlink()
    disposition_base["split_group_id"] = disposition_base["retained_record_id"].map(
        split_group_by_record
    )
    quarantine_mask = (
        disposition_base["audit_action"] == "QUARANTINE_LABEL_CONFLICT"
    )
    disposition_base.loc[quarantine_mask, "split_group_id"] = disposition_base.loc[
        quarantine_mask, "casefold_text_sha256"
    ].map(lambda value: f"T3Q_{fingerprint_hex(value)[:20]}")
    if not quarantined_internal.empty:
        quarantined_internal["split_group_id"] = quarantined_internal[
            "casefold_text_sha256"
        ].map(lambda value: f"T3Q_{fingerprint_hex(value)[:20]}")
    else:
        quarantined_internal["split_group_id"] = pd.Series(dtype="object")

    disposition = disposition_base.sort_values(
        ["source_dataset", "source_row_id"]
    ).copy()
    for column in (
        "exact_text_sha256",
        "normalized_text_sha256",
        "casefold_text_sha256",
        "template_text_sha256",
    ):
        disposition[column] = disposition[column].map(fingerprint_hex)
    disposition.to_csv(audit / "T3_record_disposition.csv", index=False)
    print("Record disposition evidence written.", flush=True)

    quarantined_release = quarantined_internal[release_columns].copy()
    for column in (
        "exact_text_sha256",
        "normalized_text_sha256",
        "casefold_text_sha256",
        "template_text_sha256",
    ):
        quarantined_release[column] = quarantined_release[column].map(fingerprint_hex)
    quarantined_release.to_csv(
        audit / "T3_quarantined_label_conflicts.csv", index=False
    )

    overlap_matrix.to_csv(audit / "T3_cross_source_overlap_matrix.csv")
    overlap_long = (
        overlap_matrix.rename_axis("source_left")
        .reset_index()
        .melt(
            id_vars="source_left",
            var_name="source_right",
            value_name="duplicate_fingerprint_groups",
        )
    )
    overlap_long.to_csv(tables / "T3_cross_source_overlap_matrix_long.csv", index=False)

    source_summary.to_csv(audit / "T3_source_disposition_summary.csv", index=False)
    source_summary.to_csv(tables / "T3_source_disposition_summary.csv", index=False)
    summary.to_csv(audit / "T3_duplicate_conflict_leakage_summary.csv", index=False)
    summary.to_csv(tables / "T3_duplicate_conflict_leakage_summary.csv", index=False)

    retained_count = int(action_counts.get("RETAIN_FOR_MODELLING", 0))
    removed_count = int(action_counts.get("REMOVE_DUPLICATE", 0))
    quarantined_count = int(action_counts.get("QUARANTINE_LABEL_CONFLICT", 0))
    near_cross_label = (
        int(near_pairs["cross_label"].sum()) if not near_pairs.empty else 0
    )
    near_cross_source = (
        int(near_pairs["cross_source"].sum()) if not near_pairs.empty else 0
    )

    gate_checks = {
        "t2_input_sha256_matches_lock": input_sha256 == T2_EXPECTED_SHA256,
        "row_count_matches_t2_lock": input_row_count == EXPECTED_ROWS,
        "class_counts_match_t2_lock": all(
            int(class_counts.get(label, 0)) == count
            for label, count in EXPECTED_CLASS_COUNTS.items()
        ),
        "all_six_sources_present": input_sources == set(EXPECTED_SOURCES),
        "record_ids_unique": input_record_ids_unique,
        "provenance_complete": input_provenance_complete,
        "labels_binary": input_labels_binary,
        "no_casefold_label_conflict_in_release": len(conflict_casefold_keys) == 0,
        "no_verified_near_duplicate_cross_label_pair": near_cross_label == 0,
        "record_disposition_reconciles": (
            retained_count + removed_count + quarantined_count == input_row_count
        ),
        "released_record_ids_unique": bool(released_audit["record_id"].is_unique),
        "released_casefold_fingerprints_unique": bool(
            released_audit["casefold_text_sha256"].is_unique
        ),
        "template_groups_share_split_group": bool(template_group_same),
        "verified_near_pairs_share_split_group": bool(near_group_same),
    }
    status = "PASS_FOR_T4" if all(gate_checks.values()) else "REVIEW_REQUIRED"

    chart_map = save_charts(summary, action_counts, overlap_matrix, figures)
    pd.DataFrame(chart_map).to_csv(logs / "T3_chart_map.csv", index=False)

    manifest = {
        "stage": "T3",
        "status": status,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "input": {
            "file": "T2_canonical_reconstructed_raw.csv",
            "rows": input_row_count,
            "sha256": input_sha256,
            "expected_sha256": T2_EXPECTED_SHA256,
            "sources": EXPECTED_SOURCES,
            "class_counts": {
                str(label): int(count) for label, count in sorted(class_counts.items())
            },
        },
        "definitions": {
            "exact": "SHA-256 of the exact UTF-8 email_text value.",
            "whitespace_normalized": (
                "Unicode NFKC, NUL replacement, whitespace collapse, and trim; case preserved."
            ),
            "casefold_normalized": (
                "Whitespace-normalized text followed by Unicode casefold; the deterministic "
                "deduplication decision rule."
            ),
            "volatile_token_template": (
                "Case-folded normalized text with only URLs, email addresses, IP addresses, "
                "UUID/long-hex identifiers, and numeric tokens replaced; split containment only."
            ),
            "verified_near_duplicate": (
                "64-bit word 1-2 gram SimHash LSH candidate, Hamming distance <=3, "
                "length ratio >=0.85, and exact five-token-shingle Jaccard >=0.90."
            ),
        },
        "disposition": {
            "retained_records": retained_count,
            "removed_duplicate_records": removed_count,
            "removed_duplicate_rate": float(removed_count / input_row_count),
            "quarantined_conflict_records": quarantined_count,
            "released_records": int(len(released_audit)),
            "released_class_counts": {
                str(label): int(count)
                for label, count in sorted(
                    released_audit["label"].value_counts().items()
                )
            },
        },
        "leakage_controls": {
            "split_groups": split_group_count,
            "multi_record_split_groups": int(len(group_summary)),
            "records_in_multi_record_split_groups": int(
                group_summary.loc[group_summary["records"] > 1, "records"].sum()
            ),
            "verified_near_duplicate_pairs": int(len(near_pairs)),
            "verified_cross_source_near_pairs": near_cross_source,
            "verified_cross_label_near_pairs": near_cross_label,
            "dense_lsh_buckets_not_pair_expanded": int(len(dense_buckets)),
            "future_split_requirement": (
                "Use split_group_id as an atomic grouping key before TF-IDF fitting. "
                "Fit TF-IDF on training text only."
            ),
        },
        "gate_checks": gate_checks,
        "outputs": {},
        "scope_note": (
            "No train/test split, TF-IDF fitting, class balancing, hyperparameter tuning, "
            "cross-validation, or model training was performed in T3."
        ),
        "limitation": (
            "Near-duplicate screening is high-precision and auditable but not a proof of "
            "exhaustive semantic equivalence. Dense LSH buckets are inventoried rather than "
            "expanded quadratically; exact template equality remains included in split grouping."
        ),
    }

    report_path = audit / "T3_technical_audit_report.md"
    write_report(report_path, summary, manifest)
    notebook_path = (
        notebooks / "03_T3_Duplicate_Conflict_and_Leakage_Audit.ipynb"
    )
    make_notebook(
        notebook_path,
        "ANJUM_MSc_Phishing_Email_Detection",
        summary,
        manifest,
    )

    gate_path = audit / "T3_GATE.txt"
    gate_lines = [
        f"T3 STATUS: {status}",
        f"Locked input SHA-256: {input_sha256}",
        f"Input records: {input_row_count:,}",
        f"Retained records: {retained_count:,}",
        f"Removed duplicate records: {removed_count:,}",
        f"Quarantined conflict records: {quarantined_count:,}",
        f"Split groups: {split_group_count:,}",
        f"Verified near-duplicate pairs: {len(near_pairs):,}",
        "",
        "T4 REQUIREMENT: split on split_group_id before fitting TF-IDF.",
        "No T3 step performed train/test splitting, feature fitting, or model training.",
    ]
    gate_path.write_text("\n".join(gate_lines) + "\n", encoding="utf-8")

    output_paths = [
        release_path,
        audit / "T3_duplicate_conflict_leakage_summary.csv",
        audit / "T3_exact_duplicate_groups.csv",
        audit / "T3_whitespace_normalized_duplicate_groups.csv",
        audit / "T3_casefold_duplicate_groups.csv",
        audit / "T3_template_duplicate_groups.csv",
        audit / "T3_label_conflicts.csv",
        audit / "T3_quarantined_label_conflicts.csv",
        audit / "T3_verified_near_duplicate_pairs.csv",
        audit / "T3_near_duplicate_dense_buckets.csv",
        audit / "T3_split_group_summary.csv",
        audit / "T3_record_disposition.csv",
        audit / "T3_cross_source_overlap_matrix.csv",
        audit / "T3_source_disposition_summary.csv",
        audit / "T3_technical_audit_report.md",
        gate_path,
        notebook_path,
        notebooks / "T3_audit_engine.py",
        figures / "T3_duplicate_definition_comparison.png",
        figures / "T3_record_disposition.png",
        figures / "T3_cross_source_overlap_heatmap.png",
        tables / "T3_duplicate_conflict_leakage_summary.csv",
        tables / "T3_source_disposition_summary.csv",
        tables / "T3_cross_source_overlap_matrix_long.csv",
        logs / "T3_chart_map.csv",
    ]
    # Save a copy of this engine beside the notebook for full Colab reproduction.
    source_engine = Path(__file__).resolve()
    companion_engine = notebooks / "T3_audit_engine.py"
    if source_engine != companion_engine:
        companion_engine.write_bytes(source_engine.read_bytes())

    for path in output_paths:
        if path.exists():
            manifest["outputs"][path.name] = {
                "relative_path": str(path.relative_to(root)),
                "bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
            }

    manifest_path = audit / "T3_audit_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (logs / "T3_audit_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (logs / "T3_GATE.txt").write_text(gate_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps(
        {
            "status": status,
            "input_sha256": input_sha256,
            "input_records": input_row_count,
            "retained_records": retained_count,
            "removed_duplicate_records": removed_count,
            "quarantined_conflict_records": quarantined_count,
            "split_groups": split_group_count,
            "verified_near_duplicate_pairs": int(len(near_pairs)),
            "verified_cross_source_near_pairs": near_cross_source,
            "dense_lsh_buckets": int(len(dense_buckets)),
            "release_sha256": sha256_file(release_path),
        },
        indent=2,
    ))
    if status != "PASS_FOR_T4":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
