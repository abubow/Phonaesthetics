"""
Exploratory data analysis for the Spotify features dataset.
Creates summary metrics plus a suite of figures saved to disk so that
heavy EDA never mutates the raw CSV.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

sns.set_theme(style="darkgrid")
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "output"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LYRICS_DIR = REPO_ROOT / "preprocessing" / "output" / "lyrics"
DEFAULT_SONGS_MAP = (
    REPO_ROOT / "data-collection" / "song-scrapper" / "songs_to_download.csv"
)


def format_relative(path: Path) -> str:
    """Return a user-friendly path relative to CWD when possible."""
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(Path.cwd()))
    except ValueError:
        return str(resolved)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EDA for Spotify features dataset")
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=None,
        help="Optional path to the CSV. Defaults to the reduced features CSV if available.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory where metrics and figures should be written.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=25000,
        help="Row count to sample for dense visualizations (defaults to 25k).",
    )
    parser.add_argument(
        "--lyrics-dir",
        type=Path,
        default=None,
        help="Directory containing cleaned lyrics to restrict the dataset (optional).",
    )
    parser.add_argument(
        "--lyrics-map",
        type=Path,
        default=None,
        help="CSV mapping lyric files to track IDs (defaults to song-scrapper list).",
    )
    return parser.parse_args()


def resolve_default_dataset() -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / "preprocessing" / "output" / "csv" / "spotify_features_reduced.csv",
        repo_root / "SpotifyFeatures.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not locate a dataset. Pass --csv-path explicitly or run preprocessing first."
    )


def load_dataset(csv_path: Path) -> pd.DataFrame:
    print(f"Loading dataset from {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


def ensure_dirs(output_dir: Path) -> Dict[str, Path]:
    figures = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    return {"output": output_dir, "figures": figures}


def collect_lyrics_track_ids(
    lyrics_dir: Path, mapping_csv: Path
) -> Set[str]:
    if not lyrics_dir.exists():
        raise FileNotFoundError(f"Lyrics directory not found: {lyrics_dir}")
    lyric_files = {
        file.name.strip()
        for file in lyrics_dir.rglob("*.txt")
        if file.is_file()
    }
    if not lyric_files:
        raise FileNotFoundError(
            f"No lyric files discovered under {lyrics_dir}. Did you run the scrapper?"
        )

    if not mapping_csv.exists():
        raise FileNotFoundError(f"Lyric mapping CSV not found: {mapping_csv}")
    mapping = pd.read_csv(
        mapping_csv,
        usecols=["track_id", "lyrics_file"],
        dtype=str,
        encoding="utf-8",
    )
    mapping["lyrics_file"] = mapping["lyrics_file"].str.strip()
    filtered = mapping[mapping["lyrics_file"].isin(lyric_files)]
    track_ids = set(filtered["track_id"].dropna().astype(str))
    if not track_ids:
        raise ValueError(
            "No overlapping track IDs between lyrics directory and mapping CSV."
        )
    return track_ids


def apply_track_filter(df: pd.DataFrame, track_ids: Set[str]) -> pd.DataFrame:
    if "track_id" not in df.columns:
        raise KeyError("track_id column missing; cannot apply lyric-based filter.")
    filtered = df[df["track_id"].astype(str).isin(track_ids)].copy()
    return filtered


def compute_core_metrics(df: pd.DataFrame) -> Dict[str, object]:
    metrics: Dict[str, object] = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
    }

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    metrics["numeric_columns_considered"] = numeric_cols

    metrics["missing_percent_top10"] = (
        df.isna().mean().sort_values(ascending=False).head(10).to_dict()
    )

    if {"duration_ms", "energy"}.issubset(df.columns):
        metrics["duration_ms_summary"] = df["duration_ms"].describe().to_dict()

    if {"tempo", "energy"}.issubset(df.columns):
        metrics["tempo_energy_corr"] = df["tempo"].corr(df["energy"])

    if {"valence", "danceability"}.issubset(df.columns):
        metrics["valence_danceability_corr"] = df["valence"].corr(df["danceability"])

    if "genre" in df.columns:
        genre_counts = df["genre"].value_counts().head(15)
        metrics["top_genres"] = genre_counts.to_dict()

    if "artist_name" in df.columns:
        metrics["top_artists_by_track_count"] = (
            df["artist_name"].value_counts().head(15).to_dict()
        )

    return metrics


def save_metrics(metrics: Dict[str, object], output_dir: Path) -> Path:
    path = output_dir / "metrics.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Wrote metric summary → {format_relative(path)}")
    return path


def downsample(df: pd.DataFrame, sample_size: int) -> pd.DataFrame:
    if sample_size <= 0 or len(df) <= sample_size:
        return df
    return df.sample(n=sample_size, random_state=42)


def plot_genre_distribution(df: pd.DataFrame, figures_dir: Path) -> Optional[Path]:
    if "genre" not in df.columns:
        return None
    counts = df["genre"].value_counts().head(20).sort_values()
    plt.figure(figsize=(10, 8))
    sns.barplot(x=counts.values, y=counts.index, palette="viridis")
    plt.title("Top 20 Genres by Track Count")
    plt.xlabel("Track count")
    plt.ylabel("Genre")
    path = figures_dir / "genre_top_20.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_duration_distribution(df: pd.DataFrame, figures_dir: Path) -> Optional[Path]:
    if "duration_ms" not in df.columns:
        return None
    minutes = df["duration_ms"] / 60000
    plt.figure(figsize=(9, 5))
    sns.histplot(minutes, bins=50, kde=True, color="#1DB954")
    plt.xlabel("Duration (minutes)")
    plt.ylabel("Track count")
    plt.title("Track Duration Distribution")
    path = figures_dir / "duration_distribution.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_tempo_energy(df: pd.DataFrame, figures_dir: Path, sample_size: int) -> Optional[Path]:
    required = {"tempo", "energy"}
    if not required.issubset(df.columns):
        return None
    sample = downsample(df[list(required)], sample_size)
    plt.figure(figsize=(7, 6))
    sns.scatterplot(
        data=sample,
        x="tempo",
        y="energy",
        s=20,
        alpha=0.4,
        edgecolor="none",
    )
    sns.regplot(
        data=sample,
        x="tempo",
        y="energy",
        scatter=False,
        color="red",
        ci=None,
    )
    plt.title("Tempo vs Energy (sampled)")
    path = figures_dir / "tempo_vs_energy.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_correlation_heatmap(df: pd.DataFrame, figures_dir: Path, sample_size: int) -> Optional[Path]:
    numeric_cols = df.select_dtypes(include=[np.number])
    if numeric_cols.empty:
        return None
    sample = downsample(numeric_cols, sample_size)
    corr = sample.corr().clip(-1, 1)
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, square=True, cbar_kws={"shrink": 0.7})
    plt.title("Correlation Heatmap (numeric features)")
    path = figures_dir / "correlation_heatmap.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_valence_vs_danceability(df: pd.DataFrame, figures_dir: Path, sample_size: int) -> Optional[Path]:
    required = {"valence", "danceability"}
    if not required.issubset(df.columns):
        return None
    sample = downsample(df[list(required)], sample_size)
    plt.figure(figsize=(7, 6))
    sns.kdeplot(
        data=sample,
        x="danceability",
        y="valence",
        fill=True,
        cmap="mako",
        thresh=0.05,
    )
    plt.title("Valence vs Danceability Density")
    plt.xlabel("Danceability")
    plt.ylabel("Valence")
    path = figures_dir / "valence_vs_danceability_density.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_time_signature_distribution(df: pd.DataFrame, figures_dir: Path) -> Optional[Path]:
    if "time_signature" not in df.columns:
        return None
    counts = df["time_signature"].value_counts().sort_values(ascending=False)
    plt.figure(figsize=(8, 5))
    sns.barplot(x=counts.index, y=counts.values, palette="crest")
    plt.title("Time Signature Distribution")
    plt.xlabel("Time signature")
    plt.ylabel("Track count")
    path = figures_dir / "time_signature_distribution.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def generate_all_plots(df: pd.DataFrame, dirs: Dict[str, Path], sample_size: int) -> List[str]:
    figures_dir = dirs["figures"]
    output_root = dirs["output"].resolve()
    plotters = [
        plot_genre_distribution,
        plot_duration_distribution,
        plot_tempo_energy,
        plot_correlation_heatmap,
        plot_valence_vs_danceability,
        plot_time_signature_distribution,
    ]
    generated: List[str] = []
    for plotter in plotters:
        try:
            if "sample_size" in plotter.__code__.co_varnames:
                path = plotter(df, figures_dir, sample_size)  # type: ignore[arg-type]
            else:
                path = plotter(df, figures_dir)  # type: ignore[arg-type]
        except Exception as exc:  # pragma: no cover - defensive logging
            print(f"[WARN] Failed to build {plotter.__name__}: {exc}")
            continue
        if path:
            resolved = path.resolve()
            print(f"Saved figure → {format_relative(resolved)}")
            try:
                rel = resolved.relative_to(output_root)
            except ValueError:
                rel = resolved.name
            generated.append(str(rel))
    return generated


def main() -> None:
    args = parse_args()
    csv_path = args.csv_path or resolve_default_dataset()
    dirs = ensure_dirs(args.output_dir)

    df = load_dataset(csv_path)
    filter_info: Optional[Dict[str, object]] = None

    lyrics_dir = args.lyrics_dir or DEFAULT_LYRICS_DIR
    lyrics_map = args.lyrics_map or DEFAULT_SONGS_MAP
    if lyrics_dir and lyrics_map:
        try:
            track_ids = collect_lyrics_track_ids(lyrics_dir, lyrics_map)
            before = len(df)
            df = apply_track_filter(df, track_ids)
            after = len(df)
            filter_info = {
                "lyrics_dir": str(lyrics_dir),
                "lyrics_map": str(lyrics_map),
                "rows_before_filter": before,
                "rows_after_filter": after,
                "unique_track_ids_with_lyrics": len(track_ids),
            }
            if after == 0:
                raise ValueError(
                    "Lyric-based filter removed all rows; ensure track IDs overlap."
                )
            print(
                f"Applied lyric filter: {after}/{before} rows retained "
                f"({after / max(before, 1):.2%})."
            )
        except (FileNotFoundError, ValueError, KeyError) as exc:
            print(f"[WARN] Skipping lyric filter: {exc}")
            filter_info = None

    metrics = compute_core_metrics(df)
    metrics["figures"] = generate_all_plots(df, dirs, args.sample_size)
    metrics["source_csv"] = str(csv_path)
    metrics["output_directory"] = str(args.output_dir)
    if filter_info:
        metrics["lyrics_filter"] = filter_info

    save_metrics(metrics, args.output_dir)
    print("EDA complete.")


if __name__ == "__main__":
    main()