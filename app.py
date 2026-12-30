"""
Sensor Stream Monitor
----------------------
Streaming GUI for continuously-logged sensor data (tab-delimited .txt file,
same layout as the original acquisition script: 2 header rows, then
Time / SPEED / POWER / FREQUENCY / VOLTAGE / CURRENT1 / CURRENT2 / Column8 / Column9).

Design notes (read before changing behaviour):
- Data is read by BYTE OFFSET, not by re-reading the whole file, so this stays
  fast no matter how large the log file grows.
- Only COMPLETE lines are parsed. If the acquisition process is mid-write on the
  last line, that partial line is left untouched and picked up on the next poll.
  This avoids the classic "half a row = NaN row" bug you get from naive tailing.
- Windows are cut on the Time column (0-300, 300-600, ...), not on row count,
  so it doesn't matter if the true sample rate drifts slightly from the
  nominal 1000 Hz.
- No Excel round-trip. Data lives in memory (pandas) between polls. If you
  want to persist a window, use the "Download this window as CSV" button.

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""

from __future__ import annotations #<-use this line if running the code on python<3.10 
import os
import time
import urllib.error
import urllib.request
from datetime import datetime
from io import StringIO
import gc
from datetime import timedelta
import base64

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks, savgol_filter
from scipy.stats import gaussian_kde, kurtosis, skew

COLUMNS = ["Time", "SPEED", "POWER", "FREQUENCY", "VOLTAGE",
           "CURRENT1", "CURRENT2", "Column8", "Column9"]
ANALYZABLE_CHANNELS = ["SPEED", "POWER", "FREQUENCY", "VOLTAGE", "CURRENT1", "CURRENT2"]

MAX_TIMESERIES_POINTS = 5000   # downsample for plotting only, not for stats/FFT
MAX_DIST_POINTS = 20000        # KDE gets slow well before 300k points


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
def compute_wall_clock_window(source_file: str, duration_sec: float) -> str:
    """Computes 'HH.MM.SS to HH.MM.SS' from filename timestamp + elapsed seconds."""
    fname = os.path.basename(source_file) if source_file else ""
    parts = os.path.splitext(fname)[0].split("_")
    # Expected format: pda{num}_{Date}_{HH.mm.ss}
    if len(parts) >= 3:
        time_str = parts[2]  # e.g., '17.47.47'
        try:
            start_dt = datetime.strptime(time_str, "%H.%M.%S")
            # Round duration up/down to nearest integer second:
            end_dt = start_dt + timedelta(seconds=int(round(duration_sec)))
            return f"{start_dt.strftime('%H.%M.%S')} to {end_dt.strftime('%H.%M.%S')}"
        except Exception:
            pass
    return f"0.000 to {duration_sec:.3f} s"

def get_dynamic_export_folder(date_folder: str, verdict: str = "") -> str:
    # Sanitize verdict string for valid Windows folder naming
    safe_verdict = (verdict.replace("'", "")
                           .replace('"', "")
                           .replace("/", "_")
                           .replace("\\", "_")
                           .strip()) if verdict else "Unclassified"
                           
    return os.path.join(date_folder, safe_verdict)


def _coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Force every column of `df` back to a proper numeric dtype.

    Why this exists: `st.session_state.buffer` and `manual_df` both start life as an
    EMPTY, untyped DataFrame (`pd.DataFrame(columns=COLUMNS)` — pandas has no data to
    infer a dtype from, so every column defaults to 'object'). Every poll concatenates
    real, already-numeric rows onto that buffer with `pd.concat`, and pandas can
    silently upcast the *result* back to 'object' dtype when one side of the concat
    started out untyped. Object dtype passes almost every pandas operation without
    complaint — but numpy's ufuncs (np.isfinite among them, used in compute_metrics()
    and plot_distribution()) refuse to run on it, raising exactly the
    "ufunc 'isfinite' not supported for the input types" crash this app was throwing.
    Calling this right after every concat keeps state from ever drifting back into
    object dtype, instead of just patching the symptom at read time."""
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def find_latest_txt_file(folder: str, nth_newest: int = 1) -> str | None:
    """Return the full path of the nth most recently MODIFIED .txt file directly inside
    `folder` (1 = latest, 2 = 2nd latest; subfolders are not searched), or None if the
    folder doesn't exist or holds fewer than `nth_newest` .txt files."""
    if not folder or not os.path.isdir(folder):
        return None
    candidates = [
        os.path.join(folder, name) for name in os.listdir(folder)
        if name.lower().endswith(".txt") and os.path.isfile(os.path.join(folder, name))
    ]
    if len(candidates) < nth_newest:
        return None
    candidates.sort(key=os.path.getmtime, reverse=True)
    return candidates[nth_newest - 1]




def read_new_rows(path: str, offset: int) -> tuple[pd.DataFrame, int]:
    """Read only newly-appended, COMPLETE lines from `path` starting at byte `offset`.
    Returns (new_rows_df, new_offset). Leaves a trailing partial line unread."""
    if not os.path.exists(path):
        return pd.DataFrame(columns=COLUMNS), offset

    size = os.path.getsize(path)
    if size <= offset:
        return pd.DataFrame(columns=COLUMNS), offset

    with open(path, "rb") as f:
        f.seek(offset)
        raw = f.read()

    last_newline = raw.rfind(b"\n")
    if last_newline == -1:
        return pd.DataFrame(columns=COLUMNS), offset  # no complete line yet

    complete_raw = raw[: last_newline + 1]
    new_offset = offset + len(complete_raw)
    text = complete_raw.decode(errors="replace")
    lines = text.splitlines()

    if offset == 0:
        lines = lines[2:]  # the two header rows, only present at the very start

    if not lines:
        return pd.DataFrame(columns=COLUMNS), new_offset

    try:
        new_df = pd.read_csv(StringIO("\n".join(lines)), sep="\t", header=None, engine="python")
    except Exception:
        return pd.DataFrame(columns=COLUMNS), new_offset

    new_df.columns = COLUMNS[: new_df.shape[1]]
    new_df = new_df.apply(pd.to_numeric, errors="coerce")
    return new_df, new_offset


# ---------------------------------------------------------------------------
# Metrics / plots (same statistics as the original script)
# ---------------------------------------------------------------------------
def compute_metrics(data: pd.Series) -> dict:
    data = data.dropna()
    data = data[np.isfinite(data)]
    mean = data.mean()
    return {
        "N": len(data),
        "Mean": mean,
        "Median": data.median(),
        "Std Dev": data.std(),
        "Variance": data.var(),
        "Skewness": skew(data) if len(data) > 2 else np.nan,
        "Kurtosis": kurtosis(data) if len(data) > 2 else np.nan,
        "CV (%)": (data.std() / mean * 100) if mean else np.nan,
    }


def plot_timeseries(df: pd.DataFrame, col: str) -> go.Figure:
    d = df[["Time", col]].dropna()
    if len(d) > MAX_TIMESERIES_POINTS:
        step = len(d) // MAX_TIMESERIES_POINTS
        d = d.iloc[::step]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["Time"], y=d[col], mode="lines",
                              line=dict(color="#3366cc", width=1.5), name=col))
    fig.update_layout(title=f"{col} — Time Series", xaxis_title="Time (s)",
                       yaxis_title=col, height=340, margin=dict(t=40, b=30))
    return fig


def compute_fft(values: np.ndarray, sampling_rate: float):
    values = values - np.mean(values)
    n = len(values)
    yf = fft(values)
    xf = fftfreq(n, 1 / sampling_rate)
    pos = xf[: n // 2]
    mag = np.abs(yf[: n // 2])
    return pos, mag


def get_fft_band(df: pd.DataFrame, col: str, sampling_rate: float, low: float, high: float):
    """FFT of the channel, masked to [low, high] Hz — the exact data the FFT plot shows,
    reused for the diagnostics below it so the FFT isn't computed twice."""
    values = df[col].dropna().values
    freqs, mags = compute_fft(values, sampling_rate)
    mask = (freqs >= low) & (freqs <= high)
    return freqs[mask], mags[mask]


def compute_fft_for_channel(df: pd.DataFrame, col: str, sampling_rate: float):
    """Raw (unmasked) FFT of the channel, so multiple bands (main plot band, shape-analysis
    band) can be sliced from it via mask_band() without recomputing the FFT each time."""
    values = df[col].dropna().values
    return compute_fft(values, sampling_rate)


def mask_band(freqs: np.ndarray, mags: np.ndarray, low: float, high: float):
    """Re-mask an already-computed FFT to a different band, without recomputing the FFT.
    Used so the shape-classification band (e.g. 100-120 Hz) can differ from the main
    FFT-plot band (e.g. 100-150 Hz) without doubling the FFT cost per render."""
    mask = (freqs >= low) & (freqs <= high)
    return freqs[mask], mags[mask]


def plot_fft(freqs: np.ndarray, mags: np.ndarray, col: str, low: float, high: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=freqs, y=mags, mode="lines",
                              line=dict(color="#cc3366", width=1.5)))
    fig.update_layout(title=f"FFT of {col} ({low:.0f}–{high:.0f} Hz)",
                       xaxis_title="Frequency (Hz)", yaxis_title="Magnitude",
                       height=340, margin=dict(t=40, b=30))
    return fig


#def compute_fft_diagnostics(freqs: np.ndarray, mags: np.ndarray, peak_prominence_frac: float) -> dict:
def compute_fft_diagnostics(freqs: np.ndarray, mags: np.ndarray) -> dict:

    """Spectral entropy, peak-to-noise ratio, envelope smoothness, and harmonic spacing
    variance — all computed on the same masked band the FFT plot shows."""
    result = {
        "Spectral Entropy": np.nan,
        "Peak-to-Noise Ratio (dB)": np.nan,
        #"Envelope Smoothness": np.nan,
        #"Harmonic Spacing Var. (Hz²)": np.nan,
    }
    if len(mags) < 4 or not np.any(mags > 0):
        return result

    # Spectral entropy: normalized Shannon entropy of the power distribution.
    power = mags ** 2
    total = power.sum()
    if total > 0:
        p = power / total
        p_nonzero = p[p > 0]
        entropy = -np.sum(p_nonzero * np.log2(p_nonzero))
        result["Spectral Entropy"] = float(entropy / np.log2(len(mags)))

    # Peak-to-noise ratio: strongest bin vs. median of the rest of the band.
    peak = mags.max()
    noise_floor = np.median(mags)
    if noise_floor > 0:
        result["Peak-to-Noise Ratio (dB)"] = float(20 * np.log10(peak / noise_floor))

    ###

    # Envelope smoothness: fraction of the spectral shape explained by a smooth trend.
    #n = len(mags)
    #window = min(21, n if n % 2 == 1 else n - 1)
    #if window >= 5 and mags.std() > 0:
    #    trend = savgol_filter(mags, window_length=window, polyorder=3)
    #    residual = mags - trend
    #    result["Envelope Smoothness"] = float(np.clip(1 - residual.std() / mags.std(), 0, 1))

    ## Harmonic spacing variance: variance of the frequency gaps between detected peaks.
    #if peak > 0:
    #    peak_idx, _ = find_peaks(mags, prominence=peak_prominence_frac * peak)
    #    if len(peak_idx) >= 3:
    #        peak_freqs = np.sort(freqs[peak_idx])
    #        result["Harmonic Spacing Var. (Hz²)"] = float(np.var(np.diff(peak_freqs)))

    return result


def bin_peaks_by_frequency(freqs: np.ndarray, mags: np.ndarray, bin_hz: float):
    """Downsample the full-window FFT (already computed over the whole 300s, unchanged)
    into bin_hz-wide frequency bins, taking the peak magnitude within each bin. Since
    bins are ordered strictly by frequency, the resulting (freq, mag) points connect
    into a well-posed function of frequency — unlike time-binning, there's no risk of
    the x-axis doubling back on itself."""
    if len(freqs) == 0:
        return np.array([]), np.array([])
    low, high = freqs.min(), freqs.max()
    n_bins = max(1, int(np.ceil((high - low) / bin_hz)))
    bin_freqs, bin_mags = [], []
    for i in range(n_bins):
        b_lo = low + i * bin_hz
        b_hi = b_lo + bin_hz
        mask = (freqs >= b_lo) & (freqs < b_hi)
        if not np.any(mask):
            continue
        local_mags = mags[mask]
        local_freqs = freqs[mask]
        peak_i = np.argmax(local_mags)
        bin_freqs.append(local_freqs[peak_i])
        bin_mags.append(local_mags[peak_i])
    return np.array(bin_freqs), np.array(bin_mags)


def plot_peak_envelope_on_fft(base_freqs, base_mags, peak_freqs, peak_mags, col, low, high, bin_hz) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=base_freqs, y=base_mags, mode="lines",
                              line=dict(color="rgba(204,51,102,0.25)", width=1),
                              name="Full-window FFT (300s, unbinned)"))
    fig.add_trace(go.Scatter(x=peak_freqs, y=peak_mags, mode="lines+markers",
                              line=dict(color="#cc3366", width=2), marker=dict(size=6),
                              name=f"Peak per {bin_hz:g} Hz bin, connected"))
    fig.update_layout(title=f"FFT of {col} ({low:.0f}–{high:.0f} Hz) — {bin_hz:g} Hz peak envelope",
                       xaxis_title="Frequency (Hz)", yaxis_title="Magnitude",
                       height=380, margin=dict(t=40, b=30), legend=dict(orientation="h", y=-0.2))
    return fig


def classify_curve_shape(x: np.ndarray, y: np.ndarray, r2_threshold: float) -> dict:
    """Fits the connected peak-envelope points (magnitude vs. frequency) with a quadratic
    and reports whether it looks parabolic vs. shows no clear shape, gated on R²-quadratic
    alone. This is a heuristic shape score you specified, not a validated weld-quality
    classifier — see UI caption."""
    result = {"r2_quadratic": np.nan, "concavity": None, "label": "Not enough data"}
    if len(x) < 5:
        return result

    ss_tot = np.sum((y - y.mean()) ** 2)
    if ss_tot <= 0:
        result["label"] = "Flat (no variation)"
        return result

    quad_coeffs = np.polyfit(x, y, 2)
    quad_pred = np.polyval(quad_coeffs, x)

    r2_quad = 1 - np.sum((y - quad_pred) ** 2) / ss_tot
    result["r2_quadratic"] = float(r2_quad)
    result["concavity"] = "downward (rise then fall)" if quad_coeffs[0] < 0 else "upward (dip then rise)"

    result["label"] = "Parabolic" if r2_quad >= r2_threshold else "No clear shape"
    return result


def plot_distribution(df: pd.DataFrame, col: str) -> go.Figure:
    data = df[col].dropna()
    data = data[np.isfinite(data)]
    if len(data) > MAX_DIST_POINTS:
        data = data.sample(MAX_DIST_POINTS, random_state=0)

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=data, histnorm="probability density",
                                marker_color="#2ca02c", opacity=0.5, name="Histogram"))

    if len(data) > 2 and data.std() > 0:
        kde = gaussian_kde(data)
        x_grid = np.linspace(data.min(), data.max(), 200)
        fig.add_trace(go.Scatter(x=x_grid, y=kde(x_grid), mode="lines",
                                  line=dict(color="#1b7a1b", width=2), name="KDE"))

    mean, median = data.mean(), data.median()
    fig.add_vline(x=mean, line_color="black",
                  annotation_text=f"Mean={mean:.3f}", annotation_position="top")
    fig.add_vline(x=median, line_dash="dash", line_color="purple",
                  annotation_text=f"Median={median:.3f}", annotation_position="bottom")

    fig.update_layout(title=f"Distribution of {col}", height=340,
                       margin=dict(t=40, b=30), showlegend=False,
                       xaxis_title=col, yaxis_title="Density")
    return fig


def fmt_seconds(x: float) -> str:
    """Seconds with up to 3 decimals and no trailing zeros (0 -> '0', 299.999 -> '299.999'), so a
    file that really spans 299.999 s is never labelled 300 s by rounding."""
    return f"{float(x):.3f}".rstrip("0").rstrip(".")


def export_filename(source_file: str, channel: str, window_start: float, window_end: float,
                    suffix: str, ext: str) -> str:
    """Export filenames are built from the SOURCE file's own name (e.g. 09_57_37.txt ->
    09_57_37), not from the moment the analysis happened, so an export can always be traced
    back to the log file it came from. The window's elapsed-second range stays in the name
    so several windows cut from one growing file don't overwrite each other."""
    stem = os.path.splitext(os.path.basename(source_file))[0] if source_file else "unknown_source"
    return f"{stem}_{channel}_{fmt_seconds(window_start)}-{fmt_seconds(window_end)}s_{suffix}.{ext}"


def export_plot_png(fig: go.Figure, folder: str, source_file: str, channel: str, window_start: float,
                     window_end: float, plot_name: str) -> tuple[bool, str]:
    """Write one Plotly figure to <folder> as a PNG, named after the source file (see
    export_filename). Returns (success, full_path_or_error_message)."""
    try:
        os.makedirs(folder, exist_ok=True)
    except Exception as e:
        return False, f"Could not create/access folder '{folder}': {e}"

    filename = export_filename(source_file, channel, window_start, window_end, plot_name, "png")
    full_path = os.path.join(folder, filename)
    try:
        fig.write_image(full_path, format="png", width=1200, height=700, scale=2)
        del fig
        return True, full_path
    except Exception as e:
        return False, (f"PNG export failed ({e}). Plot export needs Google Chrome installed on "
                        f"this PC (the 'kaleido' package drives it). If Chrome is installed in a "
                        f"non-standard place, set the BROWSER_PATH environment variable to chrome.exe.")


def _fmt_metric(v) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, (float, np.floating)):
        return "N/A" if np.isnan(v) else f"{v:,.6f}"
    return f"{v:,}" if isinstance(v, (int, np.integer)) else str(v)


def _sub_band_lines(shape_info: dict, settings: dict) -> list[str]:
    """Text block for the whole-spectrum sub-band scan, used by the metrics .txt."""
    if not settings.get("scan_on"):
        return [f"{'Sub-band scan':<28}: OFF (verdict from the shape band only)"]
    scan, failed = shape_info["scan"], shape_info["failed"]
    lines = [f"WHOLE-SPECTRUM SUB-BAND SCAN (width {settings['sub_band_hz']:g} Hz, "
             f"R2 threshold {settings['r2_threshold']:g})"]
    lines.append("-" * 60)
    lines.append(f"{'Sub-bands checked':<28}: {sum(r['status'] != 'Not enough bins' for r in scan)} of {len(scan)}")
    lines.append(f"{'Sub-bands failing':<28}: {len(failed)}"
                 + (f"  ({', '.join(r['band'] for r in failed)})" if failed else ""))
    for r in scan:
        lines.append(f"  {r['band']:<18} R2 = {_fmt_metric(r['r2']):<12} {r['status']}")
    lines.append("")
    return lines


def export_metrics_txt(folder: str, source_file: str, channel: str, window_start: float,
                       window_end: float, n_rows: int, ts_metrics: dict, fft_diag: dict,
                       shape_info: dict, settings: dict) -> tuple[bool, str]:
    """Write every metric shown on screen for one analysed window — time-series metrics, FFT
    diagnostics and the shape/good-weld verdict — to a plain .txt next to the PNGs, named after
    the source file. Independent of Chrome/kaleido, so it is written even if PNG export fails.
    Returns (success, full_path_or_error_message)."""
    try:
        os.makedirs(folder, exist_ok=True)
        full_path = os.path.join(
            folder, export_filename(source_file, channel, window_start, window_end, "metrics", "txt"))
        shape = shape_info["shape"]
        lines = [
            "SENSOR STREAM MONITOR - WINDOW METRICS",
            "=" * 60,
            f"Source file   : {os.path.basename(source_file) if source_file else 'unknown'}",
            f"Channel       : {channel}",
            f"Window        : {window_start:.3f} s - {window_end:.3f} s  ({n_rows:,} rows)",
            f"Analysed at   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Sampling rate : {settings['sampling_rate']} Hz (nominal)",
            "",
            "TIME-SERIES METRICS",
            "-" * 60,
            *[f"{k:<28}: {_fmt_metric(v)}" for k, v in ts_metrics.items()],
            "",
            f"FFT DIAGNOSTICS (FFT band {settings['fft_low']:g}-{settings['fft_high']:g} Hz)",
            "-" * 60,
            *[f"{k:<28}: {_fmt_metric(v)}" for k, v in fft_diag.items()],
            "",
            f"SHAPE CLASSIFICATION (band {settings['shape_band_low']:g}-{settings['shape_band_high']:g} Hz,"
            f" R2 threshold {settings['r2_threshold']:g})",
            "-" * 60,
            f"{'R2 (quadratic fit)':<28}: {_fmt_metric(shape['r2_quadratic'])}",
            f"{'Concavity':<28}: {shape['concavity'] or 'N/A'}",
            f"{'Shape':<28}: {'Inverted parabola' if shape_info['band_good'] else shape['label']}",
            "",
            *_sub_band_lines(shape_info, settings),
            f"{'FINAL VERDICT':<28}: {shape_info['verdict']}",
            f"{'Heuristic reading':<28}: "
            f"{'possible GOOD weld' if shape_info['is_good'] else 'possible BAD weld / not matching the good-weld rule'}",
            "",
            "Note: the shape rule is a heuristic, not a validated accept/reject gate.",
        ]
        with open(full_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return True, full_path
    except Exception as e:
        return False, f"Metrics .txt export failed: {e}"


def scan_sub_bands(raw_freqs: np.ndarray, raw_mags: np.ndarray, band_hz: float, bin_hz: float,
                   r2_threshold: float) -> list[dict]:
    """Split the WHOLE spectrum (0 Hz up to the highest FFT frequency) into band_hz-wide sub-bands,
    build the peak envelope of each, fit a quadratic, and record its R². A sub-band FAILS when its
    R² is below r2_threshold (or it is perfectly flat). A sub-band with fewer than 5 envelope bins
    is reported as 'Not enough bins' and is NOT counted as a failure."""
    rows = []
    if len(raw_freqs) == 0:
        return rows
    top = float(raw_freqs.max())
    lo = 0.0
    while lo < top:
        hi = lo + band_hz
        m = (raw_freqs >= lo) & (raw_freqs < hi)
        pf, pm = bin_peaks_by_frequency(raw_freqs[m], raw_mags[m], bin_hz)
        label = f"{lo:g}–{min(hi, top):g} Hz"
        if len(pf) < 5:
            rows.append({"band": label, "lo": lo, "hi": hi, "r2": np.nan, "status": "Not enough bins"})
        else:
            s = classify_curve_shape(pf, pm, r2_threshold)
            failed = s["label"] in ("No clear shape", "Flat (no variation)")
            rows.append({"band": label, "lo": lo, "hi": hi, "r2": s["r2_quadratic"],
                         "status": "FAIL" if failed else "ok"})
        lo = hi
    return rows


def assess_shape(raw_freqs: np.ndarray, raw_mags: np.ndarray, band_low: float, band_high: float,
                 bin_hz: float, r2_threshold: float, require_inverted: bool,
                 scan_on: bool = False, sub_band_width: float = 20.0,
                 power_idle_ratio: float = 0.0) -> dict:
    """The single source of truth for a window's good/bad-weld verdict, so the on-screen panel, the
    history log and the exports can never disagree.

    Rule: (1) if scan_on, every sub-band of the whole spectrum is checked and the weld is BAD as soon
    as ANY sub-band has R² below the threshold; (2) otherwise the shape band (e.g. 100-120 Hz) decides:
    good = inverted parabola with R² >= threshold."""
    band_f, band_m = mask_band(raw_freqs, raw_mags, band_low, band_high)
    peak_f, peak_m = bin_peaks_by_frequency(band_f, band_m, bin_hz)
    if len(peak_f) >= 5:
        shape = classify_curve_shape(peak_f, peak_m, r2_threshold)
    else:
        shape = {"r2_quadratic": np.nan, "concavity": None, "label": "Not enough data"}
    r2_val = shape["r2_quadratic"]
    band_good = not np.isnan(r2_val) and (r2_val >= r2_threshold) and (
        not require_inverted or (shape["concavity"] or "").startswith("downward")
    )

    scan = scan_sub_bands(raw_freqs, raw_mags, sub_band_width, bin_hz, r2_threshold) if scan_on else []
    failed = [r for r in scan if r["status"] == "FAIL"]

    # --- Updated Operational & Quality Verdict ---
    # If >10% of samples in the window have POWER < 10
    if not np.isnan(power_idle_ratio) and power_idle_ratio > 0.10:
        verdict = "Mill isn't Running"
        is_good = False
    elif not np.isnan(r2_val) and (r2_val >= r2_threshold) and not failed:
        verdict = "Good Weld"
        is_good = True
    else:
        verdict = "Bad Weld"
        is_good = False

    return {"band_f": band_f, "band_m": band_m, "peak_f": peak_f, "peak_m": peak_m,
            "shape": shape, "band_good": band_good, "is_good": is_good,
            "scan": scan, "failed": failed, "verdict": verdict}


def segment_into_windows(df: pd.DataFrame, window_seconds: float):
    """Split a full DataFrame into sequential [start, end) windows by Time.
    Used for manually-supplied (already-complete) data, as opposed to the
    live stream which advances one window at a time as data arrives."""
    if df.empty:
        return []
    max_t = df["Time"].max()
    n_windows = int(max_t // window_seconds) + 1
    windows = []
    for i in range(n_windows):
        start = i * window_seconds
        end = start + window_seconds
        wdf = df[(df["Time"] >= start) & (df["Time"] < end)]
        if not wdf.empty:
            windows.append((start, end, wdf))
    return windows


def parse_tabular_text(text: str, has_header_rows: bool) -> pd.DataFrame:
    """Parse pasted, uploaded, or link-fetched tab-delimited text into the standard schema."""
    lines = text.splitlines()
    if has_header_rows:
        lines = lines[2:]
    lines = [ln for ln in lines if ln.strip()]
    if not lines:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(StringIO("\n".join(lines)), sep="\t", header=None, engine="python")
    df.columns = COLUMNS[: df.shape[1]]
    return df.apply(pd.to_numeric, errors="coerce")


def fetch_url_text(url: str, timeout: float = 15.0) -> tuple[str, str]:
    """Plain HTTP(S) GET, no auth, no schema assumptions beyond 'returns text'.
    Returns (text, error) — exactly one of which is non-empty/non-None.
    This is deliberately generic: it knows nothing about iba, gRPC, or any
    specific protocol — if your link needs a proprietary client, this won't
    speak to it, it'll just fail with a clear error."""
    if not url or not url.strip():
        return "", "No URL provided."
    if not (url.startswith("http://") or url.startswith("https://")):
        return "", "URL must start with http:// or https://"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "sensor-gui/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            encoding = resp.headers.get_content_charset() or "utf-8"
        return raw.decode(encoding, errors="replace"), ""
    except urllib.error.HTTPError as e:
        return "", f"Server returned HTTP {e.code} ({e.reason})."
    except urllib.error.URLError as e:
        return "", f"Could not reach that URL: {e.reason}"
    except TimeoutError:
        return "", f"Request timed out after {timeout:g}s."
    except Exception as e:
        return "", f"Fetch failed: {e}"

def render_shape_panel(raw_freqs: np.ndarray, raw_mags: np.ndarray, 
                       power_idle_ratio: float = 0.0,
                       title_suffix: str = "") -> None:
    """Peak-envelope plot, shape metrics, whole-spectrum sub-band table and the good/bad banner.
    Used by both the live window and the manual window so they always apply the same rule."""
    st.subheader(f"Peak Envelope & Shape Classification{title_suffix}")
    st.caption(f"Shape band {shape_band_low:g}–{shape_band_high:g} Hz"
               + (f"; every {sub_band_hz:g} Hz sub-band of the whole spectrum is also checked — any sub-band "
                  f"with R² below {shape_r2_threshold:g} makes the verdict BAD." if scan_sub_bands_on
                  else "; sub-band scan is off, so only this band decides."))
    try:
        info = assess_shape(raw_freqs, raw_mags, shape_band_low, shape_band_high, peak_bin_hz,
                            shape_r2_threshold, require_inverted, scan_sub_bands_on, sub_band_hz,
                            power_idle_ratio=power_idle_ratio)
        shape, failed, scan = info["shape"], info["failed"], info["scan"]
        verdict = info["verdict"]

        if len(info["peak_f"]) < 5:
            st.info("Not enough bins in the shape band for analysis — widen the shape band or shrink the bin width.")
        else:
            st.plotly_chart(
                plot_peak_envelope_on_fft(info["band_f"], info["band_m"], info["peak_f"], info["peak_m"], channel,
                                           shape_band_low, shape_band_high, peak_bin_hz),
                width="stretch",
            )
        scols = st.columns(3)
        scols[0].metric("R² (shape band)", f"{shape['r2_quadratic']:.3f}" if not np.isnan(shape["r2_quadratic"]) else "N/A")
        scols[1].metric("Concavity", shape["concavity"] or "N/A")
        scols[2].metric("Shape", "Inverted parabola" if info["band_good"] else shape["label"])

        if scan_sub_bands_on:
            checked = [r for r in scan if r["status"] != "Not enough bins"]
            if not checked:
                st.warning("Sub-band scan is on but no sub-band has 5+ envelope bins — widen the sub-band "
                           "width or shrink the peak-envelope bin width. The scan is NOT contributing to the verdict.")
            else:
                st.markdown(f"**Whole-spectrum sub-band R²** — {len(checked)} checked, {len(failed)} below threshold")
                fig = go.Figure(go.Bar(
                    x=[r["band"] for r in scan], y=[None if np.isnan(r["r2"]) else r["r2"] for r in scan],
                    marker_color=["#d62728" if r["status"] == "FAIL" else "#2ca02c" for r in scan]))
                fig.add_hline(y=shape_r2_threshold, line_dash="dash", annotation_text="threshold")
                fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="R²", xaxis_title="Sub-band")
                st.plotly_chart(fig, width="stretch")
                with st.expander("Sub-band table"):
                    st.dataframe(pd.DataFrame([{"Sub-band": r["band"], "R²": None if np.isnan(r["r2"]) else round(r["r2"], 3),
                                                "Status": r["status"]} for r in scan]), width="stretch", hide_index=True)

        # Status alerts:
        if verdict == "Mill isn't Running":
            st.error(f"**Mill isn't Running** ({power_idle_ratio * 100:.1f}% of samples have POWER < 10)")
        elif verdict == "Good Weld":
            st.success(f"**Good Weld** (R² = {shape['r2_quadratic']:.3f} >= {shape_r2_threshold:g})")
        else:
            st.error(f"**Bad Weld** (R² = {shape['r2_quadratic']:.3f} < {shape_r2_threshold:g}" +
                    (f", {len(failed)} sub-bands failed" if failed else "") + ")")

        st.caption(
            "⚠️ Inverted-parabola-equals-good-weld is a heuristic rule you specified, not something "
            "validated against known weld outcomes here. Check it against a batch of welds with "
            "**confirmed** good/bad results before using this as an actual accept/reject gate."
        )
    except Exception as e:
        st.error(f"Shape classification failed: {e}")

def finalize_window(window_df: pd.DataFrame, source_file: str) -> None:
    """Run once for every window the live stream completes — in Folder mode that is one whole
    file, in Single file mode one window_seconds slice: make it the on-screen window, add it to
    the history log, and (if enabled) write the PNGs and the metrics .txt, all named after the
    source file. Manual Data Entry is untouched by design."""
    t_start = time.perf_counter()  # <--- START TIMER

    st.session_state.current_window = window_df

    w_start, w_end = window_df["Time"].min(), window_df["Time"].max()
    raw_f, raw_m = compute_fft_for_channel(window_df, channel, sampling_rate)
    fft_f, fft_m = mask_band(raw_f, raw_m, fft_low, fft_high)

    # Compute % of POWER samples < 10
    if "POWER" in window_df.columns and not window_df["POWER"].dropna().empty:
        p_clean = window_df["POWER"].dropna()
        idle_ratio = float((p_clean < 10).mean())
    else:
        idle_ratio = 0.0
  
    info = assess_shape(raw_f, raw_m, shape_band_low, shape_band_high, peak_bin_hz,
                        shape_r2_threshold, require_inverted, scan_sub_bands_on, sub_band_hz,
                        power_idle_ratio=idle_ratio)
    shape = info["shape"]
    ts_metrics = compute_metrics(window_df[channel])

    # metrics .txt first: it needs no browser, so it is saved even if PNG export fails
    #fft_diag = compute_fft_diagnostics(fft_f, fft_m, peak_prominence_pct / 100)
    fft_diag = compute_fft_diagnostics(fft_f, fft_m)

    # Calculate execution time in milliseconds
    elapsed_ms = (time.perf_counter() - t_start) * 1000
    st.session_state["last_analysis_time_ms"] = elapsed_ms

    log_entry = {
        "Analyzed at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Source file": os.path.basename(source_file) if source_file else "(unknown)",
        "Window (s)": f"{fmt_seconds(w_start)}–{fmt_seconds(w_end)}",
        "Rows": len(window_df),
        "Channel": channel,
        "Verdict": info["verdict"],
        "R2": round(shape["r2_quadratic"], 3) if not np.isnan(shape["r2_quadratic"]) else None,
        "Mean": round(ts_metrics["Mean"], 3) if not np.isnan(ts_metrics["Mean"]) else None,
        "Median": round(ts_metrics["Median"], 3) if not np.isnan(ts_metrics["Median"]) else None,
        "Skewness": round(ts_metrics["Skewness"], 3) if not np.isnan(ts_metrics["Skewness"]) else None,
        "Peak-to-Noise Ratio (dB)": round(fft_diag["Peak-to-Noise Ratio (dB)"],3) if not np.isnan(fft_diag["Peak-to-Noise Ratio (dB)"]) else None,
        "Noise Floor for FFT": round(np.median(fft_m),3),
        "Failed sub-bands": (", ".join(r["band"] for r in info["failed"]) or "none") if scan_sub_bands_on else "scan off",
    }
    st.session_state.processed_log.insert(0, log_entry)

    # KEEP ONLY THE MOST RECENT 100 RECORDS IN MEMORY
    if len(st.session_state.processed_log) > 100:
        st.session_state.processed_log = st.session_state.processed_log[:100]

    if not (export_enabled and export_folder.strip()):
        return

    try:
        # Extract File_date from filename: 'pda{num}_{File_date}_{HH}.{mm}.{ss}'
        fname = os.path.basename(source_file) if source_file else ""
        parts = fname.split("_")
        file_date = parts[1] if (len(parts) >= 2) & ("pda" in fname) else datetime.now().strftime("%Y-%m-%d")

        # Destination: {export_folder}/{File_date}/
        date_folder = os.path.join(export_folder, file_date)
        os.makedirs(date_folder, exist_ok=True)

        # Save processed_windows_history.csv inside {export_folder}/{File_date}
        master_csv_path = os.path.join(date_folder, "processed_windows_history.csv")
        file_exists = os.path.isfile(master_csv_path)
        pd.DataFrame([log_entry]).to_csv(master_csv_path, mode="a", header=not file_exists, index=False)

    except Exception as e:
        print(f"Warning: Could not export the data: {e}")
  
    export_results = []
    # Item 2 & 5: Auto-route export folder to {File_date}\{Verdict}\
    target_export_folder = get_dynamic_export_folder(date_folder, info["verdict"])
    export_results.append(("Metrics .txt", *export_metrics_txt(
        target_export_folder, source_file, channel, w_start, w_end, len(window_df), ts_metrics, fft_diag, info,
        {"sampling_rate": sampling_rate, "fft_low": fft_low, "fft_high": fft_high,
         "shape_band_low": shape_band_low, "shape_band_high": shape_band_high,
         "r2_threshold": shape_r2_threshold, "scan_on": scan_sub_bands_on, "sub_band_hz": sub_band_hz})))

    export_results.append(("Time series", *export_plot_png(
        plot_timeseries(window_df, channel), target_export_folder, source_file, channel, w_start, w_end, "timeseries")))
    export_results.append(("FFT", *export_plot_png(
        plot_fft(fft_f, fft_m, channel, fft_low, fft_high),
        target_export_folder, source_file, channel, w_start, w_end, "fft")))
    export_results.append(("Distribution", *export_plot_png(
        plot_distribution(window_df, channel), target_export_folder, source_file, channel, w_start, w_end, "distribution")))
    if len(info["peak_f"]) >= 5:
        shape_fig = plot_peak_envelope_on_fft(
            info["band_f"], info["band_m"], info["peak_f"], info["peak_m"], channel,
            shape_band_low, shape_band_high, peak_bin_hz)
        export_results.append(("Peak-envelope/shape", *export_plot_png(
            shape_fig, target_export_folder, source_file, channel, w_start, w_end, "shape")))
    else:
        export_results.append(("Peak-envelope/shape", False,
                               "Skipped — not enough bins in the shape band for this window"))

    st.session_state.last_export_results = export_results
    st.session_state.last_export_time = datetime.now()

    # Clean up Plotly & Kaleido memory artifacts from heap
    gc.collect()



# ---------------------------------------------------------------------------
# Page Config & Background Styling (Single Source of Truth)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="NDTS Lab — Tata Steel R&D", 
    layout="wide", 
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------------------------
# OPACITY CONTROL: Change this number anytime
# 0.25 = 25% opacity, 0.50 = 50% opacity, 0.90 = 90% opacity
# ---------------------------------------------------------------------------
IMAGE_OPACITY = 0.15  

def load_bg_base64() -> tuple[str, str]:
    """Finds background image relative to app directory and converts to base64."""
    app_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        "natural-capital-img8.png",
        "TDA_Generated_image.png",
        "rd_building.png"
    ]
    
    for filename in candidates:
        for path in [os.path.join(app_dir, filename), filename]:
            if os.path.isfile(path):
                try:
                    with open(path, "rb") as f:
                        data = base64.b64encode(f.read()).decode("utf-8")
                        ext = os.path.splitext(path)[1].lstrip(".").lower()
                        mime = "jpeg" if ext in ["jpg", "jpeg"] else "png"
                        return f"data:image/{mime};base64,{data}", filename
                except Exception:
                    pass
    return "", ""

bg_data_uri, found_filename = load_bg_base64()

if bg_data_uri:
    bg_css_rules = f"""
        /* Fixed background pseudo-element with direct opacity */
        .stApp::before {{
            content: "";
            position: fixed;
            top: 0;
            left: 0;
            width: 100vw;
            height: 100vh;
            background-image: url('{bg_data_uri}');
            background-size: cover;
            background-position: center center;
            background-repeat: no-repeat;
            opacity: {IMAGE_OPACITY} !important;
            z-index: 0;
            pointer-events: none;
        }}

        /* Force all intermediate layout containers to be transparent */
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        .main,
        section.main,
        .block-container {{
            background: transparent !important;
            background-color: transparent !important;
        }}
    """
else:
    # Visible notice if the image file is missing from the directory
    st.sidebar.warning("⚠️ Background image ('natural-capital-img8.png') not found in app folder.")
    bg_css_rules = """
        [data-testid="stAppViewContainer"], .stApp {
            background: linear-gradient(180deg, #f8fafc 0%, #e2e8f0 100%) !important;
        }
    """

st.markdown(
    f"""
    <style>
        {bg_css_rules}

        /* Content block layout */
        .main .block-container {{
            padding-top: 1.5rem !important;
            padding-bottom: 2rem !important;
            max-width: 96% !important;
            position: relative;
            z-index: 1;
        }}

        /* Metric cards with Tata Steel Blue accent */
        div[data-testid="stMetric"] {{
            background-color: rgba(255, 255, 255, 0.92) !important;
            border: 1px solid #cbd5e1 !important;
            border-left: 5px solid #004b87 !important;
            padding: 12px 18px !important;
            border-radius: 8px !important;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05) !important;
        }}
        div[data-testid="stMetric"] label {{
            color: #475569 !important;
            font-weight: 600 !important;
            font-size: 0.85rem !important;
        }}
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {{
            color: #0f172a !important;
            font-weight: 700 !important;
        }}

        /* Clean semi-opaque white cards for Plotly charts and tables */
        div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"] {{
            background-color: rgba(255, 255, 255, 0.92) !important;
            border: 1px solid #cbd5e1 !important;
            border-radius: 8px !important;
            padding: 8px !important;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04) !important;
        }}

        div[data-testid="stExpander"] {{
            background-color: rgba(255, 255, 255, 0.92) !important;
            border: 1px solid #cbd5e1 !important;
            border-radius: 8px !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)



st.sidebar.header("Configuration")

# Cleanly purge DOM cache whenever the user switches views
def on_view_change():
    st.session_state["_view_switched"] = True

view_mode = st.sidebar.radio(
    "Interface View",
    ["Operator Dashboard", "Diagnostic Sensor Stream", "Configuration & Manual Entry"],
    index=0,
    key="selected_view_mode",
    on_change=on_view_change,
)
st.sidebar.divider()
live_source_mode = st.sidebar.radio(
    "Live data source",
    ["Single file", "Folder (watch for newest .txt)"],
    horizontal=True,
    index=1,
)
if live_source_mode == "Single file":
    file_path = st.sidebar.text_input(
        "Log file path",
        value=r"C:\Users\<you>\Desktop\WeldLogs\09_57_37.txt",
    )
    folder_path = None
    settle_seconds = 5  # unused in Single file mode
    nth_newest = 1      # unused in Single file mode
else:
    file_path = None
    folder_path = st.sidebar.text_input(
        "Folder to watch",
        value=r"\\192.168.10.10\d\IBA DAT FILES\Extract files",
        help="Folder containing your sensor-data text files.",
        placeholder=r"C:\Users\<you>\Desktop\WeldLogs"
    )
    folder_file_choice = st.sidebar.radio(
        "File to analyze",
        ["Latest modified", "2nd latest modified"],
        horizontal=True,
        index=0,  # defaults to "2nd latest modified"; change to 0 for "Latest modified"
    )
    nth_newest = 1 if folder_file_choice == "Latest modified" else 2
    settle_seconds = st.sidebar.number_input(
        "Treat a file as finished after it hasn't changed for (s)", value=5, min_value=1,
        help="The selected .txt is analysed as ONE complete window, whatever its length (299 s, "
             "300 s, 420 s...), once it has stopped being written to for this long. This stops "
             "a file that is still being saved from being analysed half-written.",
    )
    st.sidebar.caption(
        "Checked every 'Poll interval' below. The newest .txt in this folder (by modified time) "
        "is analysed as a whole file as soon as it has stopped changing — it does not wait for "
        "any fixed number of seconds. Each new file is analysed in turn and added to the "
        "history log. 'Window length' below applies to Single file mode only."
    )
sampling_rate = st.sidebar.number_input("Sampling rate (Hz)", value=1000, min_value=1)
window_seconds = st.sidebar.number_input(
    "Window length (s)", value=300, min_value=1,
    help="Single file mode and Manual Data Entry cut data into windows of this length. "
         "Folder mode ignores it: each file is analysed whole, whatever its length.",
)
fft_low = st.sidebar.number_input("FFT band low (Hz)", value=100.0)
fft_high = st.sidebar.number_input("FFT band high (Hz)", value=150.0)
peak_bin_hz = st.sidebar.number_input("Peak-envelope bin width (Hz)", value=1.0, min_value=0.1, step=0.5)
shape_r2_threshold = st.sidebar.slider("Parabola shape fit threshold (R²)", 0.30, 0.95, 0.95, step=0.05)
st.sidebar.caption("Shape classification band (independent of the FFT band above):")
shape_band_low = st.sidebar.number_input("Shape band low (Hz)", value=100.0)
shape_band_high = st.sidebar.number_input("Shape band high (Hz)", value=120.0)
require_inverted = st.sidebar.checkbox("Only count downward/inverted parabola as 'good weld'", value=True)
scan_sub_bands_on = st.sidebar.checkbox(
    "Check R² of every sub-band across the whole spectrum", value=False,
    help="Splits the spectrum from 0 Hz up to half the sampling rate into sub-bands, fits a peak envelope "
         "to each, and flags the weld as BAD if R² is below the threshold in ANY of them. If none fail, "
         "the shape band above (e.g. 100-120 Hz) decides, as before.",
)
sub_band_hz = st.sidebar.number_input(
    "Sub-band width (Hz)", value=20.0, min_value=1.0, step=5.0, disabled=not scan_sub_bands_on,
    help="Each sub-band needs at least 5 peak-envelope bins, so width must be >= 5 x the bin width.",
)
#peak_prominence_pct = st.sidebar.slider("Harmonic peak prominence (% of peak)", 1, 50, 10)
poll_seconds = st.sidebar.number_input("Poll interval (s)", value=3, min_value=1)
auto_refresh = st.sidebar.checkbox("Auto-poll for new data", value=True)
channel = st.sidebar.selectbox("Channel to analyze", ANALYZABLE_CHANNELS, index=1)  # default POWER

st.sidebar.divider()
st.sidebar.subheader("Plot Export")
export_enabled = st.sidebar.checkbox(
    "Auto-export plots when a new live window completes", value=True
)
export_folder = st.sidebar.text_input(
    "Export folder path",
    value=r"C:\User\ADMIN\Desktop\Data\export",
    help="Target base directory. Auto-routes into {File_date}\\{Verdict}\\",
    placeholder=r"C:\Exports\SensorPlots or /home/user/exports",
    disabled=not export_enabled,
)
st.sidebar.caption(
    "A local folder on the machine running this app — not a cloud link. Each time a live "
    "window is analysed it saves 4 PNGs (time series, FFT, distribution, peak-envelope/shape) "
    "plus one metrics .txt (time-series metrics, FFT diagnostics, shape verdict). Files are "
    "named after the SOURCE file (e.g. 09_57_37_POWER_0-299s_fft.png), not the analysis time. "
    "Manual Data Entry is not auto-exported."
)
if export_enabled and not export_folder.strip():
    st.sidebar.warning("Enter a folder path above, or exports will be skipped.")

reset_label = ("Reset stream (re-read file from byte 0)" if live_source_mode == "Single file"
               else "Reset stream (clear history, watch from scratch)")
if st.sidebar.button(reset_label):
    st.session_state.byte_offset = 0
    st.session_state.buffer = pd.DataFrame(columns=COLUMNS)
    st.session_state.window_start = 0.0
    st.session_state.current_window = None
    st.session_state.tracked_file = None
    st.session_state.last_analyzed_sig = None
    st.session_state.processed_log = []

for key, default in [
    ("byte_offset", 0),
    ("tracked_file", None),
    ("last_analyzed_sig", None),
    ("buffer", pd.DataFrame(columns=COLUMNS)),
    ("window_start", 0.0),
    ("current_window", None),
    ("processed_log", []),
    ("manual_df", pd.DataFrame(columns=COLUMNS)),
    ("last_upload_sig", None),
    ("last_export_results", None),
    ("last_export_time", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default



MIN_ROWS_TO_ANALYZE = 10   # a file with fewer data rows than this can't give a meaningful FFT


live_fetch_error = ""   # shown as a red error
live_status = ""        # shown as a neutral info line (e.g. "waiting for the file to finish")

if live_source_mode == "Folder (watch for newest .txt)":
    # --- Folder mode: the newest .txt is analysed as ONE whole window, whatever its length ---
    folder_clean = (folder_path or "").strip()
    if not folder_clean:
        live_fetch_error = "Enter a folder path above to start watching for files."
    elif not os.path.isdir(folder_clean):
        live_fetch_error = f"'{folder_clean}' is not a folder this machine can see."
    else:
        latest_file = find_latest_txt_file(folder_clean, nth_newest=nth_newest)
        if latest_file is None:
            st.session_state.tracked_file = None
            if nth_newest == 1:
                live_fetch_error = f"No .txt files in '{folder_clean}' yet."
            else:
                live_status = f"Waiting for at least 2 .txt files in '{folder_clean}' (will analyze the 2nd latest)."
        else:
            st.session_state.tracked_file = latest_file
            try:
                stat = os.stat(latest_file)
                sig = (latest_file, stat.st_size, stat.st_mtime_ns)
                age = time.time() - stat.st_mtime
            except OSError as e:
                sig, age = None, 0.0
                live_fetch_error = f"Could not read '{os.path.basename(latest_file)}': {e}"
            if sig is not None and sig != st.session_state.last_analyzed_sig:
                if age < settle_seconds:
                    live_status = (f"'{os.path.basename(latest_file)}' is still being written — "
                                   f"analysing it once it has been unchanged for {settle_seconds}s "
                                   f"({settle_seconds - age:.0f}s to go).")
                else:
                    whole_df, _ = read_new_rows(latest_file, 0)
                    whole_df = _coerce_numeric(whole_df).dropna(subset=["Time"]) if not whole_df.empty else whole_df
                    st.session_state.last_analyzed_sig = sig   # never re-analyse this exact file state
                    if len(whole_df) < MIN_ROWS_TO_ANALYZE:
                        live_fetch_error = (f"'{os.path.basename(latest_file)}' has only {len(whole_df)} data "
                                            f"row(s) — skipped (need at least {MIN_ROWS_TO_ANALYZE}).")
                    else:
                        finalize_window(whole_df.reset_index(drop=True), latest_file)
    file_path = st.session_state.tracked_file
else:
    # --- Single file mode: tail one growing log file and cut it into window_seconds windows ---
    if file_path:
        new_df, st.session_state.byte_offset = read_new_rows(file_path, st.session_state.byte_offset)
    else:
        new_df = pd.DataFrame(columns=COLUMNS)
    if not new_df.empty:
        st.session_state.buffer = _coerce_numeric(
            pd.concat([st.session_state.buffer, new_df], ignore_index=True)
        )

    window_end = st.session_state.window_start + window_seconds
    buf = st.session_state.buffer
    # Tolerance of 1.5 sample periods: a log whose last sample is 299.999 s (not 300.000 s) must still
    # complete a 300 s window instead of waiting forever for a sample that is never written.
    sample_tol = 1.5 / sampling_rate
    if (not buf.empty) and (buf["Time"].max() >= window_end - sample_tol):
        mask = (buf["Time"] >= st.session_state.window_start) & (buf["Time"] < window_end)
        window_df = buf.loc[mask].copy()
        st.session_state.buffer = buf.loc[buf["Time"] >= window_end].copy()
        finalize_window(window_df, file_path)
        st.session_state.window_start = window_end

window_end = st.session_state.window_start + window_seconds

# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Header & Branding — NDTS Lab, R&D, Tata Steel
# ---------------------------------------------------------------------------
col_logo, col_heading = st.columns([1, 10])

with col_logo:
    st.markdown(
        """
        <div style="background: #004b87; color: white; border-radius: 8px; 
                    width: 70px; height: 70px; display: flex; flex-direction: column;
                    align-items: center; justify-content: center; font-family: 'Segoe UI', sans-serif;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.15);">
            <span style="font-size: 13px; font-weight: 800; letter-spacing: 0.5px; line-height: 1.1;">TATA</span>
            <span style="font-size: 11px; font-weight: 700; letter-spacing: 0.5px; line-height: 1.1;">STEEL</span>
            <span style="font-size: 9px; opacity: 0.85; margin-top: 2px;">R&D</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_heading:
    st.markdown(
        """
        <div style="padding-top: 2px;">
            <h1 style="margin: 0; font-size: 28px; font-weight: 800; color: #002b49; font-family: 'Segoe UI', sans-serif;">
                NDTS Lab, R&D, Tata Steel
            </h1>
            <div style="font-size: 15px; color: #475569; font-weight: 600; margin-top: 2px;">
                Tubes Weld Quality Monitor <span style="font-weight: 400; color: #64748b;">| High-Frequency Telemetry & FFT Diagnostics</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<hr style='margin-top: 12px; margin-bottom: 22px; border: 0; border-top: 1px solid #cbd5e1;'>", unsafe_allow_html=True)


# Dedicated placeholder slots to prevent element bleed between view modes
operator_slot = st.empty()
diagnostic_slot = st.empty()
manual_slot = st.empty()

# ===========================================================================
# 1. OPERATOR DASHBOARD
# ===========================================================================
if view_mode == "Operator Dashboard":
    diagnostic_slot.empty()
    manual_slot.empty()
    with operator_slot.container():
        st.subheader("Latest File Analysis")

        if not st.session_state.processed_log:
            st.info("No files analyzed yet. Waiting for incoming data stream...")
            if live_status:
                st.caption(f"Status: {live_status}")
        else:
            latest = st.session_state.processed_log[0]
            verdict = latest.get("Verdict", "Unknown")
            analyzed_at = latest.get("Analyzed at", "N/A")
            
            # Display computed wall-clock time window (e.g. 17.47.47 to 17.48.47)
            time_window_display = latest.get("Time window", latest.get("Source file", "N/A"))

            col1, col2 = st.columns([1.2, 1])
            with col1:
                st.markdown(f"**Analyzed at:** `{analyzed_at}`")
                st.markdown(f"**Time Window:** `{time_window_display}`")
                if live_status:
                    st.caption(f"Status: {live_status}")

            with col2:
                st.markdown("**Verdict:**")
                # Extra-large indicators (38px text, 48px circle)
                if verdict == "Good Weld":
                    st.markdown(
                        "<div style='display: flex; align-items: center; gap: 14px; font-size: 38px; font-weight: bold; color: #2ca02c;'>"
                        "<span style='height: 48px; width: 48px; min-width: 48px; background-color: #2ca02c; border-radius: 50%; display: inline-block;'></span>"
                        "Good Weld</div>",
                        unsafe_allow_html=True
                    )
                elif verdict == "Bad Weld":
                    st.markdown(
                        "<div style='display: flex; align-items: center; gap: 14px; font-size: 38px; font-weight: bold; color: #d62728;'>"
                        "<span style='height: 48px; width: 48px; min-width: 48px; background-color: #d62728; border-radius: 50%; display: inline-block;'></span>"
                        "Bad Weld</div>",
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        f"<div style='font-size: 34px; font-weight: 600; color: #7f7f7f; padding-top: 6px;'>{verdict}</div>",
                        unsafe_allow_html=True
                    )

        if live_fetch_error:
            st.error(f"{live_fetch_error} (will check again in {poll_seconds}s)")


# ===========================================================================
# 2. DIAGNOSTIC SENSOR STREAM
# ===========================================================================
elif view_mode == "Diagnostic Sensor Stream":
    operator_slot.empty()
    manual_slot.empty()
    with diagnostic_slot.container():
        window_caption = ("whole file (any length)" if live_source_mode == "Folder (watch for newest .txt)"
                        else f"{window_seconds}s")
        st.caption(f"Channel: **{channel}** · Window: **{window_caption}** · Nominal sampling: **{sampling_rate} Hz**")

        if st.session_state.processed_log:
            st.subheader("Processed Windows (history)")
            st.caption("Every completed window, newest first — across every file this session has worked through.")
            hist_df = pd.DataFrame(st.session_state.processed_log)
            st.dataframe(hist_df, width="stretch", hide_index=True)
            st.download_button(
                "Download history as CSV",
                data=hist_df.to_csv(index=False).encode(),
                file_name="processed_windows_history.csv",
                mime="text/csv",
                key="hist_dl_diag",
            )
            st.divider()

        if st.session_state.last_export_results is not None:
            n_ok = sum(1 for _, ok, _ in st.session_state.last_export_results if ok)
            n_total = len(st.session_state.last_export_results)
            label = f"Last auto-export — {st.session_state.last_export_time.strftime('%Y-%m-%d %H:%M:%S')} ({n_ok}/{n_total} succeeded)"
            with st.expander(label, expanded=(n_ok < n_total)):
                for name, ok, msg in st.session_state.last_export_results:
                    st.caption(f"{'✅' if ok else '❌'} {name} → {msg}")

        w = st.session_state.current_window
        if w is not None and not w.empty:
            c_head1, c_head2 = st.columns([3, 1])
            with c_head1:
                st.subheader(f"Window {w['Time'].min():.1f}s – {w['Time'].max():.1f}s ({len(w):,} rows)")
            with c_head2:
                compute_time = st.session_state.get("last_analysis_time_ms", 0.0)
                st.metric("⚡ Compute Time", f"{compute_time:.1f} ms")

            st.plotly_chart(plot_timeseries(w, channel), width="stretch")

            raw_freqs, raw_mags = compute_fft_for_channel(w, channel, sampling_rate)
            fft_freqs, fft_mags = mask_band(raw_freqs, raw_mags, fft_low, fft_high)
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(plot_fft(fft_freqs, fft_mags, channel, fft_low, fft_high), width="stretch")
            with c2:
                try:
                    st.plotly_chart(plot_distribution(w, channel), width="stretch")
                except Exception as e:
                    st.error(f"Distribution plot failed: {e}")

            st.subheader("FFT Diagnostics")
            try:
                #fft_diag = compute_fft_diagnostics(fft_freqs, fft_mags, peak_prominence_pct / 100)
                fft_diag = compute_fft_diagnostics(fft_freqs, fft_mags)
                ###
                #fcols = st.columns(4)
                #for i, (k, v) in enumerate(fft_diag.items()):
                #    display = "N/A" if (v is None or np.isnan(v)) else f"{v:,.4f}"
                #    fcols[i % 4].metric(k, display)
                ###
                fcols = st.columns(2)  # Changed from 4 to 2
                fcols[0].metric("Spectral Entropy", f"{fft_diag['Spectral Entropy']:,.4f}" if not np.isnan(fft_diag['Spectral Entropy']) else "N/A")
                fcols[1].metric("Peak-to-Noise Ratio (dB)", f"{fft_diag['Peak-to-Noise Ratio (dB)']:,.4f}" if not np.isnan(fft_diag['Peak-to-Noise Ratio (dB)']) else "N/A")
    
            except Exception as e:
                st.error(f"FFT diagnostics failed: {e}")

            p_series = w["POWER"].dropna() if "POWER" in w.columns else pd.Series(dtype=float)
            p_ratio = float((p_series < 10).mean()) if not p_series.empty else 0.0
            render_shape_panel(
                raw_freqs, raw_mags,
                power_idle_ratio=p_ratio,
            )

            st.subheader("Time-Series Metrics")
            try:
                metrics = compute_metrics(w[channel])
                cols = st.columns(4)
                for i, (k, v) in enumerate(metrics.items()):
                    display = f"{v:,.4f}" if isinstance(v, (float, np.floating)) else f"{v}"
                    cols[i % 4].metric(k, display)
            except Exception as e:
                st.error(f"Metrics failed: {e}")

            st.download_button(
                "Download this window as CSV",
                data=w.to_csv(index=False).encode(),
                file_name=f"window_{w['Time'].min():.0f}_{w['Time'].max():.0f}s.csv",
                mime="text/csv",
                key="win_dl_diag",
            )
        elif live_source_mode == "Folder (watch for newest .txt)":
            if not live_fetch_error and not live_status:
                st.info("Watching the folder — the newest .txt will be analysed as soon as it has stopped changing.")
        else:
            buffered = len(st.session_state.buffer)
            latest_t = st.session_state.buffer["Time"].max() if buffered else 0.0
            st.info(
                f"Waiting for the first complete {window_seconds}s window — "
                f"{buffered:,} rows buffered so far, latest Time = {latest_t:.1f}s "
                f"({window_end - latest_t:.1f}s of data still needed)."
            )

        if live_status:
            st.info(live_status)
        if live_fetch_error:
            st.error(f"{live_fetch_error} (will check again in {poll_seconds}s)")

        if live_source_mode == "Single file":
            st.caption(f"File offset read so far: {st.session_state.byte_offset:,} bytes · polling every {poll_seconds}s")
        else:
            tracked = st.session_state.tracked_file
            tracked_display = os.path.basename(tracked) if tracked else "none yet"
            target_label = "latest file" if nth_newest == 1 else "2nd latest file"
            st.caption(f"Watching: **{folder_path or '(no folder set)'}** · {target_label}: "
                    f"**{tracked_display}** · checking every {poll_seconds}s")


# ===========================================================================
# 3. CONFIGURATION & MANUAL DATA ENTRY
# ===========================================================================
elif view_mode == "Configuration & Manual Entry":
    operator_slot.empty()
    diagnostic_slot.empty()
    with manual_slot.container():
        st.subheader("Manual Data Entry")
        st.caption(
            "Upload, paste, or fetch-from-link data outside the live stream — same columns, "
            "tab-separated. It's processed through the identical pipeline (windowing, FFT, "
            "distribution, metrics, peak-envelope shape classification), but browsed by window "
            "instead of advancing automatically, since the whole batch is available at once. "
            "If you're actively typing in a text box below, turn off 'Auto-poll for new data' "
            "in the sidebar first — a background refresh mid-edit will reset the box."
        )

        mc1, mc2, mc3 = st.columns(3)

        with mc1:
            uploaded = st.file_uploader("Upload a file (.txt/.csv, same format as the log file)", type=["txt", "csv"])
            has_header = st.checkbox("File starts with the 2 header rows (same as the log format)", value=True)
            if uploaded is not None:
                sig = (uploaded.name, uploaded.size)
                if sig != st.session_state.last_upload_sig:
                    text = uploaded.getvalue().decode(errors="replace")
                    parsed = parse_tabular_text(text, has_header)
                    if not parsed.empty:
                        st.session_state.manual_df = _coerce_numeric(pd.concat(
                            [st.session_state.manual_df, parsed], ignore_index=True
                        ))
                        st.session_state.last_upload_sig = sig
                        st.success(f"Added {len(parsed):,} rows from {uploaded.name}.")

        with mc2:
            pasted = st.text_area(
                "...or paste rows directly (tab-separated, no header — just data rows)",
                height=120,
                placeholder="0.000\t1500.2\t60.1\t50.0\t230.5\t10.1\t10.0\t0\t0",
            )
            if st.button("Add pasted rows"):
                if pasted.strip():
                    parsed = parse_tabular_text(pasted, has_header_rows=False)
                    if not parsed.empty:
                        st.session_state.manual_df = _coerce_numeric(pd.concat(
                            [st.session_state.manual_df, parsed], ignore_index=True
                        ))
                        st.success(f"Added {len(parsed):,} rows from pasted text.")
                else:
                    st.warning("Nothing to add — the box is empty.")

        with mc3:
            link_url = st.text_input(
                "...or fetch from a link (HTTP/HTTPS, returns the same tab-separated data)",
                placeholder="https://example.com/latest-data",
            )
            link_has_header = st.checkbox("Link response starts with the 2 header rows", value=False)
            if st.button("Fetch from link"):
                text, err = fetch_url_text(link_url)
                if err:
                    st.error(f"Fetch failed: {err}")
                else:
                    parsed = parse_tabular_text(text, link_has_header)
                    if parsed.empty:
                        st.warning("Fetched the link, but got 0 parseable rows — check the response format "
                                    "matches tab-separated Time/SPEED/POWER/... and the header-rows checkbox above.")
                    else:
                        st.session_state.manual_df = _coerce_numeric(pd.concat(
                            [st.session_state.manual_df, parsed], ignore_index=True
                        ))
                        st.success(f"Added {len(parsed):,} rows fetched from the link.")
            st.caption("Plain GET, no authentication. If your link needs an API key or token, tell me and I'll add a field for it.")

        if st.button("Clear all manual data"):
            st.session_state.manual_df = pd.DataFrame(columns=COLUMNS)
            st.session_state.last_upload_sig = None

        manual_df = st.session_state.manual_df
        if not manual_df.empty:
            manual_windows = segment_into_windows(manual_df, window_seconds)
            st.caption(f"{len(manual_df):,} manual rows loaded, spanning {manual_df['Time'].max():.1f}s "
                    f"→ segmented into {len(manual_windows)} window(s) of {window_seconds}s.")

            labels = [f"Window {i+1}: {s:.1f}s – {e:.1f}s ({len(d):,} rows)" for i, (s, e, d) in enumerate(manual_windows)]
            choice = st.selectbox("Select a window to analyze", options=range(len(labels)), format_func=lambda i: labels[i])
            _, _, mw = manual_windows[choice]

            st.plotly_chart(plot_timeseries(mw, channel), width="stretch")

            # Benchmark manual computation
            t_manual_start = time.perf_counter()

            manual_raw_freqs, manual_raw_mags = compute_fft_for_channel(mw, channel, sampling_rate)
            manual_fft_freqs, manual_fft_mags = mask_band(manual_raw_freqs, manual_raw_mags, fft_low, fft_high)
            mcol1, mcol2 = st.columns(2)
            with mcol1:
                st.plotly_chart(plot_fft(manual_fft_freqs, manual_fft_mags, channel, fft_low, fft_high),
                                width="stretch")
            with mcol2:
                try:
                    st.plotly_chart(plot_distribution(mw, channel), width="stretch")
                except Exception as e:
                    st.error(f"Distribution plot failed: {e}")

            st.subheader("FFT Diagnostics (manual window)")
            try:
                #manual_fft_diag = compute_fft_diagnostics(manual_fft_freqs, manual_fft_mags, peak_prominence_pct / 100)
                manual_fft_diag = compute_fft_diagnostics(manual_fft_freqs, manual_fft_mags)
                ###
                # mfcols = st.columns(4)
                #for i, (k, v) in enumerate(manual_fft_diag.items()):
                #    display = "N/A" if (v is None or np.isnan(v)) else f"{v:,.4f}"
                #    mfcols[i % 4].metric(k, display)
                ###
                mfcols = st.columns(2)  # Changed from 4 to 2
                mfcols[0].metric("Spectral Entropy", f"{manual_fft_diag['Spectral Entropy']:,.4f}" if not np.isnan(manual_fft_diag['Spectral Entropy']) else "N/A")
                mfcols[1].metric("Peak-to-Noise Ratio (dB)", f"{manual_fft_diag['Peak-to-Noise Ratio (dB)']:,.4f}" if not np.isnan(manual_fft_diag['Peak-to-Noise Ratio (dB)']) else "N/A")
            
            except Exception as e:
                st.error(f"FFT diagnostics failed: {e}")

            m_p_series = mw["POWER"].dropna() if "POWER" in mw.columns else pd.Series(dtype=float)
            m_p_ratio = float((m_p_series < 10).mean()) if not m_p_series.empty else 0.0
            render_shape_panel(
                manual_raw_freqs, manual_raw_mags,
                power_idle_ratio=m_p_ratio,
                title_suffix=" (manual window)",
            )

            st.subheader("Time-Series Metrics (manual window)")
            try:
                manual_metrics = compute_metrics(mw[channel])
                mcols = st.columns(4)
                for i, (k, v) in enumerate(manual_metrics.items()):
                    display = f"{v:,.4f}" if isinstance(v, (float, np.floating)) else f"{v}"
                    mcols[i % 4].metric(k, display)
            except Exception as e:
                st.error(f"Metrics failed: {e}")

            manual_duration_ms = (time.perf_counter() - t_manual_start) * 1000

            # Render compute time badge
            st.caption(f"⚡ **Analysis computed in:** `{manual_duration_ms:.1f} ms`")

            st.download_button(
                "Download this manual window as CSV",
                data=mw.to_csv(index=False).encode(),
                file_name=f"manual_window_{choice+1}.csv",
                mime="text/csv",
                key="win_dl_manual",
            )
        else:
            st.caption("No manual data loaded yet.")

# ===========================================================================
# 4. AUTO-POLL REFRESH (Runs at the very bottom outside all conditionals)
# ===========================================================================
if auto_refresh:
    time.sleep(poll_seconds)
    st.rerun()
