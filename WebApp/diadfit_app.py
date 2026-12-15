""" DiadFit web app: the Fermi diad fitting workflow (steps 1-4 of the worked examples) for WITEC spectra.
Step 1 fits the Ne lines and builds a drift-correction model, step 2 finds the diads and sorts the spectra into
groups, step 3 fits the diads group by group, and step 4 merges the fits with the metadata and applies the Ne
correction (and optionally a densimeter). Follows the Example 1a notebooks in docs/Examples/Fitting_Fermi_Diads.
"""

import io
import os
import sys
import inspect
import re
import shutil
import zipfile
import tempfile
import threading
import time
import warnings
import contextlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
import DiadFit as pf
import DiadFit.ne_lines as _ne_lines
import DiadFit.Polynomial_Ne_fitting as _poly_ne
import DiadFit.cosmicray_filter as _crr
from tqdm import tqdm as _plain_tqdm

st.set_page_config(page_title="DiadFit", page_icon="🔬", layout="wide", initial_sidebar_state="expanded")

# DiadFit is written for Jupyter: the Ne-line loops use tqdm.notebook (needs ipywidgets) and the cosmic-ray
# filter calls IPython's display(). Swap in plain equivalents so the same functions run on a server.
_ne_lines.tqdm = _plain_tqdm
_poly_ne.tqdm = _plain_tqdm
_crr.display = lambda *a, **k: None

HERE = Path(__file__).resolve().parent
EXAMPLE_1A = HERE.parent / "docs" / "Examples" / "Fitting_Fermi_Diads" / "Example1a_Gas_Cell_Calibration"
FILETYPES = ["headless_txt", "Renishaw_txt", "HORIBA_txt", "Witec_ASCII", "headless_csv", "head_csv"]
FILETYPE_HELP = ("headless_txt: two tab-separated columns, no header (WITEC export). "
                 "Renishaw_txt: WiRE export with a '#Wave  #Intensity' header. "
                 "HORIBA_txt: LabSpec export with '#Acq. time' header lines. "
                 "headless_csv / head_csv: two comma-separated columns, without / with a header row. "
                 "The type is detected from the files when you load them.")


def detect_filetype(path):
    """Guess DiadFit's filetype for one spectrum file from its first lines (None if unsure)."""
    try:
        with open(path, encoding="latin-1") as fh:
            lines = [ln for ln in (fh.readline() for _ in range(6)) if ln.strip()]
    except OSError:
        return None
    if not lines:
        return None
    first = lines[0].strip()

    def numeric(line, sep):
        parts = [p for p in line.strip().split(sep) if p.strip()]
        try:
            return len(parts) >= 2 and all(np.isfinite(float(p)) for p in parts[:2])
        except ValueError:
            return False

    if first.startswith("#Acq. time"):
        return "HORIBA_txt"
    if first.startswith("#Wave") or (first.startswith("#") and "\t" in lines[0]):
        return "Renishaw_txt"
    if first.startswith("//Exported") or first.startswith("[Header]"):
        return "Witec_ASCII"
    if "\t" in lines[0]:
        return "headless_txt" if numeric(lines[0], "\t") else None
    if "," in lines[0]:
        return "headless_csv" if numeric(lines[0], ",") else ("head_csv" if len(lines) > 1 and numeric(lines[1], ",")
                                                              else None)
    return None
MAX_SPECTRA = 400  # per session, to stay within a free hosting tier's memory
GROUPS = ("Weak", "Medium", "Strong")
SEPARATORS = {"Space": " ", "Underscore (_)": "_", "Hyphen (-)": "-"}
STEPS = ("Data", "1 · Neon lines", "2 · Classify diads", "3 · Fit diads", "3b · Secondary peaks (optional)",
         "4 · Combine and export")
STEP_COMBINE = STEPS[5]
ss = st.session_state


@st.cache_resource
def _lock():
    """matplotlib's pyplot is not thread-safe, and Streamlit runs each user's session in its own thread."""
    return threading.Lock()


# %% ----------------------------------------------------------------
# helpers

def workspace():
    """This session's private folder, with Spectra and Metadata subfolders that DiadFit reads from and writes to."""
    if "ws" not in ss or not Path(ss.ws).exists():
        _clean_old_workspaces()
        ss.ws = tempfile.mkdtemp(prefix="diadfit_")
    for sub in ("Spectra", "Metadata", "Outputs"):
        Path(ss.ws, sub).mkdir(exist_ok=True)
    return Path(ss.ws)


def _clean_old_workspaces(max_age_h=12):
    """Streamlit has no end-of-session hook, so remove other sessions' folders once they are old."""
    now = time.time()
    for d in Path(tempfile.gettempdir()).glob("diadfit_*"):
        try:
            if now - d.stat().st_mtime > max_age_h * 3600:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


def spectra_path():
    return str(workspace() / "Spectra")


def meta_path():
    return str(workspace() / "Metadata")


def out_path():
    return str(workspace() / "Outputs")


# Ne lines offered for the drift correction: NIST lines in air with intensity >= 5000, within the diad region
NE_MIN_INTENSITY = 4999          # calculate_Ne_line_positions keeps lines with intensity > this
NE_SHIFT_RANGE = (700, 1600)     # cm-1
NE_DEFAULT_EM = (565.66588, 576.44188)  # nm in air; ~1117 and ~1447 cm-1 with a 532 nm laser


# fit_Ne_lines can skip writing its figure to disk (save_figure, newer DiadFit); the app only displays it
NE_FIT_EXTRA = ({"save_figure": False} if "save_figure" in inspect.signature(pf.fit_Ne_lines).parameters else {})


# The diad fit functions always save their (large, 12 x 16 in) figure to disk at the config's dpi (default 200).
# The app never shows that file, so save it at low resolution: much faster.
DIAD_SAVE_DPI = ({"dpi": 40} if "dpi" in getattr(pf.diad1_fit_config, "__dataclass_fields__", {}) else {})


def call(fn, *args, _dpi=100, _figs=True, **kw):
    """Runs a DiadFit function, returning (result, figures as PNG bytes, printed text). Figures are closed.
    _figs=False closes the figures without rendering them (faster when the app draws its own)."""
    printed = io.StringIO()
    t0 = time.perf_counter()
    with _lock(), warnings.catch_warnings(), contextlib.redirect_stdout(printed), contextlib.redirect_stderr(io.StringIO()):
        t_lock = time.perf_counter() - t0
        warnings.simplefilter("ignore")
        before = set(plt.get_fignums())
        t1 = time.perf_counter()
        try:
            out = fn(*args, **kw)
        finally:
            t_fn = time.perf_counter() - t1
            figs = []
            for n in plt.get_fignums():
                if n not in before:
                    fig = plt.figure(n)
                    if _figs:
                        buf = io.BytesIO()
                        fig.savefig(buf, format="png", dpi=_dpi)  # no bbox_inches="tight": it renders twice
                        figs.append(buf.getvalue())
                    plt.close(fig)
        # Timing, printed to the terminal running streamlit (not the page) to find slow steps
        print(f"[timing] {getattr(fn, '__name__', fn)}: waited {t_lock:.1f} s for lock, ran {t_fn:.1f} s, "
              f"figures {time.perf_counter() - t1 - t_fn:.1f} s", file=sys.__stderr__, flush=True)
    return out, figs, printed.getvalue()


@st.cache_data(max_entries=64, show_spinner=False)
def ne_identify_cached(path, filename, filetype, id_cfg, mtime):
    """identify_Ne_lines with its figure, cached so reruns that change nothing do not redo it.
    mtime is only part of the cache key (a re-uploaded file with the same name is re-read)."""
    (Ne, df_peaks), figs, _ = call(pf.identify_Ne_lines, config=id_cfg, path=path, filename=filename,
                                   filetype=filetype, plot_figure=True)
    return Ne, df_peaks, figs


@st.cache_data(max_entries=64, show_spinner=False)
def ne_fit_cached(path, filename, prefix, fit_cfg, Ne, c1, c2, p1, p2, const_params=False):
    """fit_Ne_lines with its figure, cached on the spectrum and all the settings."""
    test, figs, _ = call(pf.fit_Ne_lines, Ne=Ne, filename=filename, path=path, prefix=prefix, config=fit_cfg,
                         Ne_center_1=c1, Ne_center_2=c2, Ne_prom_1=p1, Ne_prom_2=p2,
                         const_params=const_params, close_figure=False, **NE_FIT_EXTRA)
    return test, figs


def show_figs(figs, caption=None):
    for f in figs:
        st.image(f, caption=caption, width="stretch")


def pair(label, default, key, step=1.0, help=None):
    """Two number inputs side by side, for a (low, high) window."""
    st.markdown(f"<small>{label}</small>", unsafe_allow_html=True, help=help)
    a, b = st.columns(2)
    # Defaults go through session state (not value=) so window_picker can also set these inputs
    ss.setdefault(key + "_lo", float(default[0]))
    ss.setdefault(key + "_hi", float(default[1]))
    lo = a.number_input("from", step=step, key=key + "_lo", label_visibility="collapsed")
    hi = b.number_input("to", step=step, key=key + "_hi", label_visibility="collapsed")
    return (lo, hi)


def _set_pair(key, lo, hi):
    """Callback: write a (low, high) window into the two number inputs made by pair(key)."""
    ss[key + "_lo"], ss[key + "_hi"] = float(lo), float(hi)


# Background-window editor: a Plotly.js plot (loaded from the Plotly CDN in the browser, so no Python package is
# needed) whose shaded windows are editable shapes. Dragging a window, or either of its edges, sends the new
# positions back to Python, which updates the matching number inputs.
_WINDOW_EDITOR_JS = r"""
function loadPlotly() {
  if (window.Plotly) return Promise.resolve(window.Plotly);
  if (!window.__dfwPlotly) {
    window.__dfwPlotly = new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = 'https://cdn.plot.ly/plotly-2.35.2.min.js';
      s.onload = () => resolve(window.Plotly);
      s.onerror = () => reject(new Error('Could not load Plotly'));
      document.head.appendChild(s);
    });
  }
  return window.__dfwPlotly;
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const el = parentElement.querySelector('.dfw-plot');
  el._dfwNames = data.windows.map(w => w.name);
  el._dfwSend = setTriggerValue;
  loadPlotly().then(Plotly => {
    const shapes = data.windows.map(w => ({
      type: 'rect', xref: 'x', yref: 'paper', x0: w.lo, x1: w.hi, y0: 0, y1: 1,
      fillcolor: w.color, opacity: 0.3, line: { color: w.color, width: 2 }, layer: 'below', editable: true }));
    const annotations = data.windows.map(w => ({
      x: (w.lo + w.hi) / 2, y: 1, xref: 'x', yref: 'paper', text: w.name, showarrow: false,
      yanchor: 'bottom', font: { size: 10, color: w.color } }));
    const trace = { x: data.x, y: data.y, type: 'scatter', mode: 'lines', line: { color: 'black', width: 1 },
                    hovertemplate: '%{x:.1f} cm⁻¹, %{y:.0f}<extra></extra>' };
    const layout = { height: 260, margin: { l: 55, r: 10, t: 26, b: 42 }, showlegend: false, dragmode: false,
                     xaxis: { title: { text: 'Raman shift (cm⁻¹)' }, range: data.xrange },
                     yaxis: { title: { text: 'Counts' }, range: data.yrange },
                     shapes: shapes, annotations: annotations,
                     paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)' };
    const config = { edits: { shapePosition: true }, displayModeBar: false, responsive: true };
    Plotly.react(el, [trace], layout, config).then(() => {
      if (el._dfwBound) return;
      el._dfwBound = true;
      el.on('plotly_relayout', ev => {
        if (!Object.keys(ev).some(k => k.startsWith('shapes'))) return;
        const out = el.layout.shapes.map((sh, i) => ({
          name: el._dfwNames[i], lo: Math.min(sh.x0, sh.x1), hi: Math.max(sh.x0, sh.x1) }));
        el._dfwSend('windows', out);
      });
    });
  }).catch(err => { el.textContent = 'Could not load the interactive plot (no internet?). '
                                     + 'Set the windows with the number boxes instead.'; });
}
"""

try:
    _window_editor = st.components.v2.component(
        "diadfit_window_editor", html='<div class="dfw-plot" style="width:100%;height:260px"></div>',
        js=_WINDOW_EDITOR_JS, isolate_styles=False)
except AttributeError:  # Streamlit without st.components.v2
    _window_editor = None

_WINDOW_COLOURS = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]

# Stacked-spectra picker for step 3b: each spectrum is drawn on its own row (as in DiadFit's
# plot_secondary_peaks), with a tick box by its name. Clicking a spectrum or its name toggles it.
_STACK_PICKER_JS = r"""
function loadPlotly() {
  if (window.Plotly) return Promise.resolve(window.Plotly);
  if (!window.__dfwPlotly) {
    window.__dfwPlotly = new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = 'https://cdn.plot.ly/plotly-2.35.2.min.js';
      s.onload = () => resolve(window.Plotly);
      s.onerror = () => reject(new Error('Could not load Plotly'));
      document.head.appendChild(s);
    });
  }
  return window.__dfwPlotly;
}

function label(r, on) {
  return '<span style="font-size:16px">' + (on ? '☑' : '☐') + '</span> ' + r.name;
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const el = parentElement.querySelector('.dfs-plot');
  el.style.height = data.height + 'px';
  el._dfsRows = data.rows;
  el._dfsOn = data.rows.map(r => r.fit);
  el._dfsSend = setTriggerValue;
  const n = data.rows.length;
  loadPlotly().then(Plotly => {
    const traces = data.rows.map(r => ({
      x: r.x, y: r.y, type: 'scatter', mode: 'lines', showlegend: false,
      line: { color: r.fit ? '#d62728' : '#c4c4c4', width: 1.3 },
      hovertemplate: r.name + '<br>%{x:.1f} cm⁻¹<extra></extra>' }));
    const st = data.rows.map((r, i) => [r, i]).filter(([r]) => r.star);
    traces.push({ x: st.map(([r]) => r.star[0]), y: st.map(([r]) => r.star[1]), customdata: st.map(([, i]) => i),
      type: 'scatter', mode: 'markers', showlegend: false, hoverinfo: 'skip',
      marker: { symbol: 'star', size: 13, color: '#ffd700', line: { color: 'black', width: 1 } } });
    data.refs.forEach(ref => traces.push({
      x: [ref.x, ref.x], y: [-0.5, n + 0.5], type: 'scatter', mode: 'lines', name: ref.name, hoverinfo: 'skip',
      line: { color: ref.color, width: 1, dash: ref.dash || 'solid' } }));
    const annotations = data.rows.map((r, i) => ({
      xref: 'paper', x: 1.005, yref: 'y', y: r.mid, xanchor: 'left', yanchor: 'middle', showarrow: false,
      captureevents: true, text: label(r, el._dfsOn[i]), font: { size: 12, color: el._dfsOn[i] ? '#111' : '#999' } }));
    const layout = {
      height: data.height, margin: { l: 10, r: data.right, t: 40, b: 45 }, dragmode: false, hovermode: 'closest',
      legend: { orientation: 'h', x: 0.5, xanchor: 'center', y: 1.0, yanchor: 'bottom', font: { size: 11 } },
      xaxis: { title: { text: 'Raman shift (cm⁻¹)' }, range: data.xrange, fixedrange: true },
      yaxis: { range: [-0.4, n + 0.2], showticklabels: false, showgrid: false, zeroline: false, fixedrange: true },
      shapes: [{ type: 'rect', xref: 'x', yref: 'paper', x0: data.band[0], x1: data.band[1], y0: 0, y1: 1,
                 fillcolor: 'blue', opacity: 0.08, line: { width: 0 }, layer: 'below' }],
      annotations: annotations, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)' };
    const config = { displayModeBar: false, responsive: true };
    Plotly.react(el, traces, layout, config).then(() => {
      if (el._dfsBound) return;
      el._dfsBound = true;
      const toggle = i => {
        const rows = el._dfsRows;
        if (i == null || i < 0 || i >= rows.length) return;
        el._dfsOn[i] = !el._dfsOn[i];
        const on = el._dfsOn[i];
        Plotly.restyle(el, { 'line.color': on ? '#d62728' : '#c4c4c4' }, [i]);
        const upd = {};
        upd['annotations[' + i + '].text'] = label(rows[i], on);
        upd['annotations[' + i + '].font.color'] = on ? '#111' : '#999';
        Plotly.relayout(el, upd);
        el._dfsSend('picks', rows.map((r, j) => ({ name: r.name, fit: el._dfsOn[j] })));
      };
      el.on('plotly_clickannotation', ev => toggle(ev.index));
      el.on('plotly_click', ev => {
        const p = ev.points && ev.points[0];
        if (!p) return;
        const nrows = el._dfsRows.length;
        if (p.curveNumber < nrows) toggle(p.curveNumber);
        else if (p.curveNumber === nrows && p.customdata != null) toggle(p.customdata);
      });
    });
  }).catch(err => { el.textContent = 'Could not load the interactive plot (no internet?). '
                                     + 'Use the list below the figure instead.'; });
}
"""

try:
    _stack_picker = st.components.v2.component(
        "diadfit_stack_picker", html='<div class="dfs-plot" style="width:100%;height:400px"></div>',
        js=_STACK_PICKER_JS, isolate_styles=False)
except AttributeError:  # Streamlit without st.components.v2
    _stack_picker = None

# Reference lines drawn by DiadFit's plot_secondary_peaks
_SEC_REFS = [("Na₂CO₃", 1078, "green", None), ("CaCO₃", 1085, "cornflowerblue", None), ("MgCO₃", 1094, "cyan", None),
             ("Dolomite", 1097, "blue", None), ("CaSO₄", 1131, "grey", None), ("MgSO₄", 1136, "rosybrown", "dash"),
             ("SO₂", 1151, "black", None)]


def _apply_windows(chart_key, windows, offset):
    """Component callback: copy the dragged windows into their number inputs."""
    res = ss.get(chart_key)
    vals = getattr(res, "windows", None)
    if vals is None and isinstance(res, dict):
        vals = res.get("windows")
    for w in vals or []:
        key = windows.get(w.get("name"), (None,))[0]
        if key:
            _set_pair(key, round(float(w["lo"]) - offset, 2), round(float(w["hi"]) - offset, 2))


def window_picker(xy, windows, chart_key, x_range=None, offset=0.0, y_to_peak=False):
    """Spectrum with the background windows as boxes you can drag, or resize by dragging an edge.
    `windows` maps a label to (pair key, default window); windows are stored relative to `offset`
    (0 for absolute positions, the line centre for Ne windows). y_to_peak: y axis up to the tallest peak in the
    range (e.g. the diad), instead of zoomed to the background."""
    x, y = np.asarray(xy[:, 0], float), np.asarray(xy[:, 1], float)
    if x_range is not None:
        keep = (x >= x_range[0]) & (x <= x_range[1])
        x, y = x[keep], y[keep]
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 2:
        st.caption("No data in this range.")
        return
    if _window_editor is None:
        st.caption("Draggable windows need a newer Streamlit (st.components.v2). Use the number boxes.")
        return
    wins = []
    for i, (name, (key, default)) in enumerate(windows.items()):
        lo, hi = ss.get(key + "_lo", default[0]), ss.get(key + "_hi", default[1])
        wins.append(dict(name=name, lo=float(offset + lo), hi=float(offset + hi),
                         color=_WINDOW_COLOURS[i % len(_WINDOW_COLOURS)]))
    ymin = float(y.min())
    if y_to_peak:
        ytop = float(y.max()) + 0.05 * (float(y.max()) - ymin) + 1e-9
    else:
        ymax = float(np.percentile(y, 95))
        ytop = ymax + 0.5 * (ymax - ymin) if ymax > ymin else ymax + 1
    data = dict(x=np.round(x, 3).tolist(), y=np.round(y, 2).tolist(), windows=wins,
                xrange=[float(x.min()), float(x.max())], yrange=[ymin, ytop])
    _window_editor(data=data, key=chart_key,
                   on_windows_change=lambda: _apply_windows(chart_key, windows, offset))
    same = [a for i, a in enumerate(wins) for b in wins[i + 1:] if (a["lo"], a["hi"]) == (b["lo"], b["hi"])]
    st.caption("Drag a box to move it, or drag its left or right edge to resize it."
               + ("" if y_to_peak else " The y axis is zoomed to the background; tall peaks are cut off.")
               + (" Two windows have the same range, so one is hidden under the other." if same else ""))


def parse_ranges(text):
    """'1308-1309, 1100-1200' -> [[1308, 1309], [1100, 1200]]"""
    out = []
    for part in re.split(r"[;,]", text or ""):
        m = re.match(r"\s*(-?[\d.]+)\s*[-–to]+\s*(-?[\d.]+)\s*$", part)
        if m:
            out.append([float(m.group(1)), float(m.group(2))])
    return out


def _clean_choice(value, options):
    """Undo display labels: Streamlit can return a radio's shown label (e.g. 'Strong (5) ✓') instead of the
    option itself when the label changes, such as when a step's ✓ appears. Map it back to the option."""
    if value is None or value in options:
        return value
    v = re.sub(r"\s*\(\d+\)$", "", str(value).replace(" ✓", "").strip())
    return v if v in options else (options[0] if options else None)


def _clean_radio_state(key, options):
    """Fix a radio's stored value before the widget is drawn (it must be one of its options)."""
    if key in ss and ss[key] not in options:
        ss[key] = _clean_choice(ss[key], options)


def select_names(names, include, exclude):
    """Names containing any of the comma-separated include strings (all names if none) and none of the excludes."""
    inc = [s.strip() for s in include.split(",") if s.strip()]
    exc = [s.strip() for s in exclude.split(",") if s.strip()]
    return [n for n in names if (not inc or any(s in n for s in inc)) and not any(s in n for s in exc)]


def base_name(name):
    """Name used to match spectra, fits and metadata: no extension, no cosmic-ray suffix, and no numeric prefix
    (e.g. '01 ') when the prefix setting is on. DiadFit strips the prefix from some outputs but not others, and a
    name may already have lost it, so only a leading number plus separator is removed."""
    name = re.sub(r"_CRR_DiadFit", "", str(name))
    name = re.sub(r"\.(txt|csv)$", "", name)
    s = settings()
    if s.get("prefix") and s.get("prefix_str"):
        name = re.sub(rf"^\d+{re.escape(s['prefix_str'])}", "", name)
    return name


def settings():
    return ss.get("settings", dict(filetype="headless_txt", prefix=True, prefix_str=" ", trupower=True))


def spectra_ext():
    return ".csv" if settings()["filetype"].endswith("csv") else ".txt"


def raw_spectra():
    """Uploaded spectra, without the cleaned copies the cosmic-ray filter writes next to them."""
    return sorted(f for f in os.listdir(spectra_path()) if f.endswith(spectra_ext()) and "_CRR_DiadFit" not in f)


def meta_files():
    return sorted(f for f in os.listdir(meta_path()) if f.endswith(".txt"))


def to_excel(sheets):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
    return buf.getvalue()


def is_spectrum_meta(path):
    """True for the Info file of a spectrum; False for the Info file of a video image or image scan, which
    WITEC exports with the same name (different number) and which has no acquisition parameters."""
    try:
        with open(path, encoding="latin-1") as fh:
            head = fh.read(3000)
    except OSError:
        return False
    first = head.lstrip().splitlines()[0] if head.strip() else ""
    if first.startswith("Video Image") or "Video System:" in head:
        return False
    return "Integration Time" in head or "Spectral Center" in head or "Excitation Wavelength" in head


def stitch_metadata(files):
    """WITEC metadata (time, power, integration time...) for the given spectra, keyed by base file name.
    Video-image Info files share a spectrum's name, so they are skipped rather than allowed to replace it."""
    meta_names = {}
    for m in meta_files():
        if is_spectrum_meta(os.path.join(meta_path(), m)):
            meta_names.setdefault(base_name(m), m)
    wanted = [meta_names[b] for b in dict.fromkeys(base_name(f) for f in files) if b in meta_names]
    no_file = sorted({base_name(f) for f in files} - set(meta_names))
    missing = [f"{m} (no metadata file)" for m in no_file]
    if not wanted:
        return None, missing
    s = settings()
    meta, _, _ = call(pf.stitch_metadata_in_loop_witec, path=meta_path(), Allfiles=wanted, prefix=s["prefix"],
                      str_prefix=s["prefix_str"], trupower=s["trupower"])
    meta = meta.copy()
    meta["name_for_matching"] = [base_name(f) for f in meta["filename"]]
    # DiadFit skips metadata it cannot read as a spectrum's (e.g. the Info file of a video image)
    unread = sorted({base_name(f) for f in files} - set(no_file) - set(meta["name_for_matching"]))
    return meta, missing + [f"{u} (metadata not readable as a spectrum's)" for u in unread]


def done(step):
    return {"Data": "files" in ss, STEPS[1]: "ne_model" in ss, STEPS[2]: "groups" in ss,
            STEPS[3]: bool(ss.get("fits")), STEPS[4]: bool(ss.get("sec_fits")),
            STEP_COMBINE: "final" in ss}.get(step, False)


def need(*keys, msg):
    if any(k not in ss for k in keys):
        st.info(msg)
        st.stop()


# %% ----------------------------------------------------------------
# Data

def page_data():
    st.header("Load your spectra")
    st.markdown(
        "Upload the WITEC spectra for one session (Ne lines and diads together) and their metadata files. "
        "The metadata (exported **Info** text files, with the same names as the spectra) give the time of each "
        "acquisition, which the Ne drift correction needs.")
    src = st.radio("Data", ["Example 1a: gas cell calibration (WITEC)", "Upload files"], horizontal=True,
                   label_visibility="collapsed")
    s = dict(settings())
    if src.startswith("Example"):
        st.caption(f"`docs/Examples/Fitting_Fermi_Diads/Example1a_Gas_Cell_Calibration`: "
                   "77 Ne spectra and 77 CO₂ gas-cell diad spectra, WITEC alpha300R, headless .txt files.")
        if not EXAMPLE_1A.exists():
            st.error("The example folder is not in this installation.")
            return
    else:
        pick = st.radio("Select", ["Whole folders", "Individual files"], horizontal=True, key="up_mode",
                        help="Whole folders: choose the folder of spectra and the folder of metadata, and every "
                             ".txt/.csv file in them (and their subfolders) is loaded.")
        mode = "directory" if pick == "Whole folders" else True
        c1, c2 = st.columns(2)
        try:
            up_spec = c1.file_uploader("Spectra" + (" folder" if mode == "directory" else ""),
                                       accept_multiple_files=mode, type=["txt", "csv"], key=f"up_spec_{pick}",
                                       help="All spectra from the session: Ne lines and diads. Metadata files "
                                            "that end up here are recognised and moved to metadata.")
            up_meta = c2.file_uploader("Metadata (WITEC Info files)" + (" folder" if mode == "directory" else ""),
                                       accept_multiple_files=mode, type=["txt"], key=f"up_meta_{pick}",
                                       help="Same file names as the spectra.")
        except Exception:  # Streamlit too old for folder upload
            st.caption("Folder upload needs a newer Streamlit; select the files instead.")
            up_spec = c1.file_uploader("Spectra", accept_multiple_files=True, type=["txt", "csv"])
            up_meta = c2.file_uploader("Metadata (WITEC Info files)", accept_multiple_files=True, type=["txt"])
        up_zip = st.file_uploader("Or one .zip with a spectra folder and a metadata folder", type=["zip"],
                                  help="Files in a folder whose name contains 'meta' are treated as metadata.")
    with st.expander("File settings", expanded=not src.startswith("Example")):
        c1, c2, c3 = st.columns(3)
        s["filetype"] = c1.selectbox("Spectra file type", FILETYPES, index=FILETYPES.index(s["filetype"]),
                                     help=FILETYPE_HELP)
        s["prefix"] = c2.checkbox("File names start with a number", value=s["prefix"],
                                  help="E.g. '06 Ne_line.txt', as in WITEC's numbered exports. The number is ignored "
                                       "when matching spectra to their metadata, so the numbers do not need to agree.")
        s["prefix_str"] = SEPARATORS[c2.selectbox(
            "Character after the number", list(SEPARATORS), disabled=not s["prefix"],
            index=list(SEPARATORS.values()).index(s["prefix_str"]) if s["prefix_str"] in SEPARATORS.values() else 0,
            help="Space for '06 Ne_line.txt', underscore for '06_Ne_line.txt'.")]
        s["trupower"] = c3.checkbox("WITEC TruPower", value=s["trupower"],
                                    help="Read laser power from TruPower in the metadata.")

    if st.button("Load data", type="primary"):
        ws = workspace()
        for sub in ("Spectra", "Metadata", "Outputs"):
            shutil.rmtree(ws / sub, ignore_errors=True)
            (ws / sub).mkdir()
        for k in [k for k in ss.keys() if k not in ("ws",)]:
            del ss[k]
        if src.startswith("Example"):
            for f in (EXAMPLE_1A / "Spectra").glob("*.txt"):
                if "_CRR_DiadFit" not in f.name:
                    shutil.copy(f, ws / "Spectra" / f.name)
            for f in (EXAMPLE_1A / "Metadata").glob("*.txt"):
                shutil.copy(f, ws / "Metadata" / f.name)
            s.update(filetype="headless_txt", prefix=False, trupower=False)
        else:
            def is_witec_meta(data: bytes) -> bool:
                # WITec Info/metadata files are text headers, not two numeric columns
                head = data[:2000].decode("latin-1", errors="replace")
                return any(k in head for k in ("[Header]", "Spectrograph", "Integration Time", "Objective", "//Exported"))

            moved_to_meta = []  # files uploaded as spectra that turned out to be metadata

            def save(name, data, force_meta=False):
                dest = "Metadata" if (force_meta or is_witec_meta(data)) else "Spectra"
                if not force_meta and dest == "Metadata":
                    moved_to_meta.append(Path(name).name)
                target = ws / dest / Path(name).name
                if target.exists() and target.read_bytes() != data:
                    st.warning(f"Two different files named '{target.name}' went to {dest}; the second replaced the first.")
                target.write_bytes(data)

            for f in up_spec or []:
                save(f.name, f.getvalue())
            for f in up_meta or []:
                save(f.name, f.getvalue(), force_meta=True)
            if up_zip is not None:
                try:
                    with zipfile.ZipFile(io.BytesIO(up_zip.getvalue())) as z:
                        for info in z.infolist():
                            p = Path(info.filename)
                            if info.is_dir() or p.name.startswith(".") or "__MACOSX" in p.parts:
                                continue
                            if info.file_size > 50_000_000:
                                continue  # not a spectrum
                            in_meta_folder = any("meta" in part.lower() for part in p.parts[:-1])
                            save(p.name, z.read(info), force_meta=in_meta_folder)
                except zipfile.BadZipFile:
                    st.error("Could not open the .zip file.")
                    return


        # Detect the spectra file type from the files themselves (e.g. Renishaw exports have a header row)
        if not src.startswith("Example"):
            found = {detect_filetype(str(ws / "Spectra" / f)) for f in sorted(os.listdir(ws / "Spectra"))[:20]}
            found.discard(None)
            if len(found) == 1 and (ft := found.pop()) != s["filetype"]:
                ss.ft_note = (f"These look like **{ft}** files, so the spectra file type was changed from "
                              f"{s['filetype']} to {ft} (see File settings).")
                s["filetype"] = ft
        ss.settings = s
        n_spec = len(raw_spectra())
        moved = [] if src.startswith("Example") else moved_to_meta
        if moved:
            st.warning(f"{len(moved)} file(s) uploaded as spectra are WITEC metadata (Info) files and were treated as "
                       f"metadata: {', '.join(moved[:5])}{' ...' if len(moved) > 5 else ''}. Upload the exported "
                       "spectra (two columns of numbers) in the Spectra box.")
        if n_spec == 0:
            if moved:
                st.error("No spectra found: every file in the Spectra box is a metadata (Info) file. Spectra and "
                         "their Info files share names, so check you picked the spectra, not the Info files.")
            else:
                st.error("No spectra found. Check the file type setting matches your files (.txt or .csv).")
            return
        if n_spec > MAX_SPECTRA:
            shutil.rmtree(ws / "Spectra")
            (ws / "Spectra").mkdir()
            st.error(f"{n_spec} spectra is more than this web app handles ({MAX_SPECTRA}). Split the session, "
                     "or run the notebooks locally.")
            return
        ss.files = raw_spectra()
        st.rerun()

    if "files" in ss:
        files, metas = ss.files, {base_name(m) for m in meta_files()}
        no_meta = [f for f in files if base_name(f) not in metas]
        if ss.get("ft_note"):
            st.info(ss.ft_note)
        st.success(f"Loaded {len(files)} spectra and {len(meta_files())} metadata files. Go to "
                   + (f"**{QUICK}** in the sidebar." if ss.get("mode") == QUICK else f"**{STEPS[1]}** in the sidebar."))
        if no_meta and ss.get("mode") != QUICK:  # quick peak fitting does not use metadata
            st.warning(f"{len(no_meta)} spectra have no metadata file with the same name, so they will have no "
                       f"acquisition time: {', '.join(no_meta[:10])}{' ...' if len(no_meta) > 10 else ''}")
        with st.expander("Files"):
            st.dataframe(pd.DataFrame({"Spectrum": files, "Metadata": [base_name(f) in metas for f in files]}),
                         hide_index=True)


# %% ----------------------------------------------------------------
# Step 1: Ne lines

def page_neon():
    need("files", msg="Load your data first (**Data** in the sidebar).")
    s = settings()
    st.header("Step 1: Fit the Ne lines")
    st.markdown("Fits the two Ne lines in each Ne spectrum. The ratio of the measured to the theoretical "
                "separation is the correction factor for that time; a polynomial through these factors over the "
                "session corrects the diad splitting in step 4. Check one spectrum, then fit them all.")

    left, right = st.columns([1, 1.6], gap="large")
    with left:
        st.subheader("Ne spectra")
        c1, c2 = st.columns(2)
        inc = c1.text_input("File names contain", "Ne, NE", key="ne_inc", help="Comma-separated; any of these.")
        exc = c2.text_input("But not", "diad", key="ne_exc")
        ne_files = select_names(ss.files, inc, exc)
        st.caption(f"{len(ne_files)} Ne spectra selected.")
        if not ne_files:
            st.stop()

        st.subheader("Laser and lines")
        c1, c2, c3 = st.columns(3)
        wavelength = c1.number_input("Laser wavelength (nm)", value=532.046, step=0.001, format="%.3f", key="ne_wl")
        # Strong Ne emission lines (NIST, in air) converted to Raman shift for this laser wavelength
        ne_tab, _, _ = call(pf.calculate_Ne_line_positions, wavelength=wavelength, cut_off_intensity=NE_MIN_INTENSITY)
        ne_tab = ne_tab[ne_tab["Raman_shift (cm-1)"].between(*NE_SHIFT_RANGE)]
        if len(ne_tab) < 2:
            st.error("Fewer than two strong Ne lines fall in the diad region for this laser wavelength. "
                     "Check the wavelength.")
            st.stop()
        shift_of = dict(zip(ne_tab["Ne emission line in air"], ne_tab["Raman_shift (cm-1)"]))
        ems = list(shift_of)  # options are the emission wavelengths, so choices persist when the laser changes

        def default_em(ref_em, ref_shift):
            return ref_em if ref_em in shift_of else min(ems, key=lambda e: abs(shift_of[e] - ref_shift))

        label = lambda e: f"{shift_of[e]:.2f} cm⁻¹  (Ne {e:.3f} nm)"
        em1 = c2.selectbox("Line 1 (cm⁻¹)", ems, index=ems.index(default_em(NE_DEFAULT_EM[0], 1117)),
                           format_func=label, key="ne_l1_em",
                           help="Ne lines in air (NIST) at this laser wavelength. Default: the line at ~1117 cm⁻¹ "
                                "for a 532 nm laser (Ne 565.666 nm).")
        em2 = c3.selectbox("Line 2 (cm⁻¹)", ems, index=ems.index(default_em(NE_DEFAULT_EM[1], 1447)),
                           format_func=label, key="ne_l2_em",
                           help="Default: the line at ~1447 cm⁻¹ for a 532 nm laser (Ne 576.442 nm).")
        if em1 == em2:
            st.error("Choose two different Ne lines.")
            st.stop()
        line1, line2 = sorted((float(shift_of[em1]), float(shift_of[em2])))
        ideal_split = line2 - line1
        st.caption(f"Theoretical separation of these lines: **{ideal_split:.4f} cm⁻¹** "
                   f"({line1:.2f} and {line2:.2f} cm⁻¹ at {wavelength:.3f} nm).")

        with st.expander("Peak identification"):
            st.caption("Adjust the parameters until the Ne peaks of interest are marked with a yellow star.")
            c1, c2, c3 = st.columns(3)
            id_kw = dict(height=c1.number_input("Height", value=10.0, key="ne_h"),
                         distance=c2.number_input("Distance", value=1.0, key="ne_d"),
                         prominence=c3.number_input("Prominence", value=100.0, key="ne_p"),
                         width=c1.number_input("Width", value=1.0, key="ne_w"),
                         threshold=c2.number_input("Threshold", value=0.6, key="ne_t"),
                         n_peaks=int(c3.number_input("Number of peaks", value=6, step=1, key="ne_n")))
            ex = parse_ranges(st.text_input("Exclude ranges (cm⁻¹)", "", key="ne_ex", help="E.g. 1300-1310, 1400-1405"))
            id_cfg = pf.Neon_id_config(peak1_cent=line1, peak2_cent=line2, exclude_range_1=ex[0] if ex else None,
                                       exclude_range_2=ex[1] if len(ex) > 1 else None, **id_kw)
        with st.expander("Peak fit"):
            c1, c2 = st.columns(2)
            model = c1.selectbox("Peak shape", ["PseudoVoigtModel", "VoigtModel"], key="ne_shape")
            peaks_1 = c2.selectbox("Peaks fitted to line 1", [1, 2], index=1, key="ne_pk1n",
                                   help="2 fits the small shoulder next to the lower Ne line.")
            c1, c2 = st.columns(2)
            pk1_sigma = c1.number_input("Line 1 σ", value=0.6, step=0.1, key="ne_s1")
            pk2_sigma = c2.number_input("Line 2 σ", value=0.3, step=0.1, key="ne_s2")
            lh = pair("Shoulder offset from line 1 (min, max)", (0.5, 3), "ne_lh", 0.5)
            x_range_peak = st.number_input("x range for peak plot", value=5.0, key="ne_xr")
            span1 = pair("Fit span around line 1", (-10, 8), "ne_span1")
            span2 = pair("Fit span around line 2", (-10, 10), "ne_span2")
            n_poly2 = int(st.number_input("Background polynomial order, line 2", value=2, step=1, key="ne_np2"))
        with st.expander("Background windows (relative to each line, cm⁻¹)"):
            st.caption("Or set them by dragging on the spectrum: see **Set background windows on the spectrum** "
                       "on the right, under the peak identification plot.")
            b = dict(lower_bck_pk1=pair("Line 1: lower", (-40, -25), "ne_b1"),
                     upper_bck1_pk1=pair("Line 1: upper 1", (40, 70), "ne_b2"),
                     upper_bck2_pk1=pair("Line 1: upper 2", (40, 70), "ne_b3"),
                     lower_bck_pk2=pair("Line 2: lower", (-40, -30), "ne_b4"),
                     upper_bck1_pk2=pair("Line 2: upper 1", (10, 15), "ne_b5"),
                     upper_bck2_pk2=pair("Line 2: upper 2", (25, 40), "ne_b6"))
        fit_cfg = pf.Ne_peak_config(model_name=model, DeltaNe_ideal=ideal_split, peaks_1=peaks_1,
                                    LH_offset_mini=list(lh), pk1_sigma=pk1_sigma, pk2_sigma=pk2_sigma,
                                    x_range_peak=x_range_peak, x_span_pk1=list(span1), x_span_pk2=list(span2),
                                    N_poly_pk2_baseline=n_poly2, **b)

    with right:
        st.subheader("Check one spectrum")
        test_file = st.selectbox("Spectrum", ne_files, key="ne_test")
        # 1. Peak identification, plotted as in the DiadFit notebook (whole spectrum + zoom on each line)
        try:
            mtime = os.path.getmtime(os.path.join(spectra_path(), test_file))
            Ne, df_peaks, id_figs = ne_identify_cached(spectra_path(), test_file, s["filetype"], id_cfg, mtime)
        except UnicodeDecodeError:
            st.error(f"{test_file} is not a readable spectrum: it looks like a metadata/Info file or has a "
                     "different text encoding. Check it was uploaded as a spectrum, not metadata.")
            st.stop()
        except Exception as e:
            st.error(f"Could not identify the Ne lines in {test_file}: {type(e).__name__}: {e}. "
                     "Adjust the peak identification settings.")
            st.stop()
        st.markdown("**Peak identification**")
        st.caption("Adjust the parameters until the Ne peaks of interest are marked with a yellow star.")
        show_figs(id_figs)
        st.dataframe(df_peaks, hide_index=True)

        with st.expander("Set background windows on the spectrum (drag the boxes)", expanded=True):
            st.caption("Shaded: current background windows. They are stored relative to each line, so they "
                       "follow the line from spectrum to spectrum.")
            c1_ = float(df_peaks["Peak1_cent"].iloc[0])
            c2_ = float(df_peaks["Peak2_cent"].iloc[0])
            st.markdown(f"<small>Line 1 (~{c1_:.1f} cm⁻¹)</small>", unsafe_allow_html=True)
            window_picker(Ne, {"Line 1: lower": ("ne_b1", (-40, -25)), "Line 1: upper 1": ("ne_b2", (40, 70)),
                               "Line 1: upper 2": ("ne_b3", (40, 70))},
                          "ne_win1", x_range=(c1_ - 80, c1_ + 100), offset=c1_)
            st.markdown(f"<small>Line 2 (~{c2_:.1f} cm⁻¹)</small>", unsafe_allow_html=True)
            window_picker(Ne, {"Line 2: lower": ("ne_b4", (-40, -30)), "Line 2: upper 1": ("ne_b5", (10, 15)),
                               "Line 2: upper 2": ("ne_b6", (25, 40))},
                          "ne_win2", x_range=(c2_ - 80, c2_ + 80), offset=c2_)

        # 2. Peak fit
        try:
            with st.spinner("Fitting..."):
                test, figs = ne_fit_cached(spectra_path(), test_file, s["prefix"], fit_cfg, Ne,
                                           float(df_peaks["Peak1_cent"].iloc[0]), float(df_peaks["Peak2_cent"].iloc[0]),
                                           float(df_peaks["Peak1_prom"].iloc[0]), float(df_peaks["Peak2_prom"].iloc[0]))
        except Exception as e:
            st.error(f"Could not fit {test_file}: {type(e).__name__}: {e}. Adjust the peak fit settings.")
            st.stop()
        st.markdown("**Peak fit**")
        show_figs(figs)
        found = df_peaks[["Peak1_cent", "Peak2_cent"]].iloc[0].to_numpy(dtype=float)
        if np.isnan(found).any() or np.abs(found - [line1, line2]).max() > 10:
            st.error(f"The Ne lines were not found near {line1:.0f} and {line2:.0f} cm⁻¹ in this spectrum (found "
                     f"{found[0]:.1f} and {found[1]:.1f}). Check the line positions and the peak identification settings.")
        elif not 0.99 < test["Ne_Corr"].iloc[0] < 1.01:
            st.warning("This correction factor is far from 1, so the fit is probably wrong. Check the fit and the settings.")
        m1, m2 = st.columns(2)
        m1.metric("Ne correction factor", f"{test['Ne_Corr'].iloc[0]:.6f}")
        m2.metric("Measured separation", f"{test['deltaNe'].iloc[0]:.4f} cm⁻¹")
        use_sigma = st.checkbox("Use this spectrum's fitted σ for all spectra", value=True, key="ne_use_sigma",
                                help="As in the notebook: speeds up and stabilises the batch fit.")

    st.divider()
    if st.button(f"Fit all {len(ne_files)} Ne spectra", type="primary"):
        cfg = fit_cfg
        if use_sigma:
            cfg.pk1_sigma, cfg.pk2_sigma = float(test["pk1_sigma"].iloc[0]), float(test["pk2_sigma"].iloc[0])
        with st.spinner(f"Fitting {len(ne_files)} Ne spectra..."):
            try:
                df, _, _ = call(pf.loop_Ne_lines, files=ne_files, spectra_path=spectra_path(), filetype=s["filetype"],
                                config_ID_peaks=id_cfg, config=cfg, df_fit_params=df_peaks, prefix=s["prefix"],
                                plot_figure=False, const_params=True)
            except Exception as e:
                st.error(f"Batch fit failed: {type(e).__name__}: {e}")
                st.stop()
            meta, missing = stitch_metadata(ne_files)
        if meta is None:
            st.error("None of the Ne spectra has a metadata file, so there are no times to build a drift model from.")
            st.stop()
        df["name_for_matching"] = [base_name(f) for f in df["filename"]]
        combo = df.merge(meta.drop(columns=["filename"]), on="name_for_matching").sort_values("sec since midnight")
        ss.ne_fits = combo.reset_index(drop=True)
        ss.ne_missing = missing
        # settings used for the batch, so any single fit can be redrawn exactly as it was fitted
        ss.ne_batch = dict(files=list(ne_files), id_cfg=id_cfg, cfg=cfg, filetype=s["filetype"], prefix=s["prefix"])
        ss.pop("ne_model", None)

    if "ne_fits" not in ss:
        st.stop()
    neon_model_section()


def neon_model_section():
    combo = ss.ne_fits
    st.subheader("Drift model")
    if ss.get("ne_missing"):
        st.warning(f"{len(ss.ne_missing)} Ne spectra have no usable metadata (no acquisition time), so they are "
                   f"left out: {', '.join(ss.ne_missing[:8])}{' ...' if len(ss.ne_missing) > 8 else ''}")
    c1, c2, c3, c4 = st.columns(4)
    number_av = int(c1.number_input("Neighbours to compare", value=3, step=1, key="ne_nav",
                                    help="filter_Ne_Line_neighbours: drops points far from the median of their neighbours."))
    offset = c2.number_input("Allowed offset", value=0.001, step=0.0001, format="%.5f", key="ne_off")
    max_err = c3.number_input("Maximum 1σ", value=0.0001, step=0.00001, format="%.6f", key="ne_maxerr",
                              help="Points with a larger fit uncertainty are dropped.")
    n_poly = int(c4.number_input("Polynomial order", value=2, min_value=0, max_value=6, step=1, key="ne_npoly"))
    filt, _, _ = call(pf.filter_Ne_Line_neighbours, df_combo=combo, number_av=number_av, offset=offset)
    keep = (np.asarray(filt) > 0) & ~(combo["1σ_Ne_Corr"] > max_err).to_numpy()
    if keep.sum() <= n_poly:
        st.error("Too few points left for this polynomial order.")
        st.stop()
    pkl = os.path.join(out_path(), "Neon_corr_model.pkl")
    call(pf.generate_Ne_corr_model, time=combo["sec since midnight"][keep], Ne_corr=combo.loc[keep], N_poly=n_poly,
         CI=0.67, pkl_name=pkl)
    ss.ne_model = pkl
    t = np.linspace(combo["sec since midnight"].min(), combo["sec since midnight"].max(), 200)
    curve, _, _ = call(pf.calculate_Ne_corr_std_err_values, pickle_str=pkl, new_x=pd.Series(t), CI=0.67)

    pts = pd.DataFrame({"time (h)": combo["sec since midnight"] / 3600, "Ne_Corr": combo["Ne_Corr"],
                        "lo": combo["Ne_Corr"] - combo["1σ_Ne_Corr"], "hi": combo["Ne_Corr"] + combo["1σ_Ne_Corr"],
                        "Used": np.where(keep, "Used", "Excluded"), "file": combo["filename"]})
    cv = pd.DataFrame({"time (h)": t / 3600, "fit": curve["preferred_values"], "lo": curve["lower_values"],
                       "hi": curve["upper_values"]})
    x = alt.X("time (h):Q", title="Time (hours since midnight)", scale=alt.Scale(zero=False))
    band = alt.Chart(cv).mark_area(opacity=0.25, color="#4c78a8").encode(x=x, y="lo:Q", y2="hi:Q")
    line = alt.Chart(cv).mark_line(color="#4c78a8").encode(x=x, y="fit:Q")
    err = alt.Chart(pts).mark_rule(color="#888").encode(x=x, y="lo:Q", y2="hi:Q")
    dots = alt.Chart(pts).mark_point(filled=True, size=60).encode(
        x=x, y=alt.Y("Ne_Corr:Q", title="Ne correction factor", scale=alt.Scale(zero=False)),
        color=alt.Color("Used:N", scale=alt.Scale(domain=["Used", "Excluded"], range=["#4c78a8", "#e45756"]),
                        legend=alt.Legend(title=None, orient="top")),
        shape=alt.Shape("Used:N", scale=alt.Scale(domain=["Used", "Excluded"], range=["circle", "cross"]), legend=None),
        tooltip=["file", alt.Tooltip("Ne_Corr:Q", format=".6f"), alt.Tooltip("time (h):Q", format=".2f")])
    st.altair_chart((band + line + err + dots).properties(height=380).interactive(), width="stretch")
    st.caption(f"{int(keep.sum())} of {len(keep)} Ne spectra used; line and band: order-{n_poly} polynomial and its "
               "1σ confidence interval. This model is used in step 4.")
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("Download Ne fits (Excel)", to_excel({"Ne_fits": combo.assign(Used=keep)}),
                       file_name="Ne_line_fits.xlsx")
    d2.download_button("Download Ne model (.pkl)", Path(pkl).read_bytes(), file_name="Neon_corr_model.pkl",
                       help="Upload this in step 4 of a later session to reuse the model.")
    with st.expander("All Ne fits"):
        st.dataframe(combo.assign(Used=keep), hide_index=True)
    ne_fit_viewer(combo, keep)


def ne_fit_viewer(combo, keep):
    """Redraw the fit of any Ne spectrum from the batch, with the batch settings (cached, drawn on demand)."""
    b = ss.get("ne_batch")
    if not b:
        return
    st.subheader("Check the Ne fits")
    status = {base_name(f): ("used" if k else "excluded", c)
              for f, k, c in zip(combo["filename"], keep, combo["Ne_Corr"])}

    def label(f):
        u = status.get(base_name(f))
        return f"{f}  ·  {u[0]}, Ne_Corr {u[1]:.6f}" if u else f"{f}  ·  not in the model (no metadata)"

    files = b["files"]
    if ss.get("ne_view") not in files:
        ss["ne_view"] = files[0]

    def step(d):
        ss["ne_view"] = files[(files.index(ss["ne_view"]) + d) % len(files)]

    c0, c1, c2, c3 = st.columns([0.6, 0.6, 6, 1.4], vertical_alignment="bottom")
    c0.button("◀", key="ne_view_prev", on_click=step, args=(-1,), help="Previous fit")
    c1.button("▶", key="ne_view_next", on_click=step, args=(1,), help="Next fit")
    f = c2.selectbox("Ne spectrum", files, format_func=label, key="ne_view",
                     help="Each fit is redrawn with the settings used for the batch.")
    c3.caption(f"{files.index(f) + 1} of {len(files)}")
    try:
        mtime = os.path.getmtime(os.path.join(spectra_path(), f))
        Ne, dfp, _ = ne_identify_cached(spectra_path(), f, b["filetype"], b["id_cfg"], mtime)
        with st.spinner("Drawing fit..."):
            _, figs = ne_fit_cached(spectra_path(), f, b["prefix"], b["cfg"], Ne,
                                    float(dfp["Peak1_cent"].iloc[0]), float(dfp["Peak2_cent"].iloc[0]),
                                    float(dfp["Peak1_prom"].iloc[0]), float(dfp["Peak2_prom"].iloc[0]),
                                    const_params=True)
    except Exception as e:
        st.error(f"Could not redraw the fit for {f}: {type(e).__name__}: {e}")
        return
    half, _ = st.columns(2)  # figure at about half the page width
    with half:
        show_figs(figs)


# %% ----------------------------------------------------------------
# Step 2: classify diads

# Cosmic-ray threshold. DiadFit's filter multiplies a pixel's fractional jumps above its two neighbours, so pure
# noise of relative size r gives factors of about r². A ray must stand well clear of that.
CRR_SIGMAS = 6
CRR_MIN_FACTOR = 0.001  # Example 1a value; WITEC spectra (noise ~0.3% of counts) stay at this


@st.cache_data(show_spinner=False, max_entries=32)
def relative_noise(path, files, filetype):
    """Median pixel-to-pixel noise as a fraction of the counts (robust, so peaks and rays barely affect it)."""
    rels = []
    for f in files:
        try:
            y = np.asarray(pf.get_data(path=path, filename=f, filetype=filetype)[:, 1], float)
        except Exception:
            continue
        y = y[np.isfinite(y)]
        if len(y) < 20 or np.median(y) <= 0:
            continue
        d = np.diff(y)
        sigma = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
        rels.append(sigma / np.median(y))
    return float(np.median(rels)) if rels else float("nan")


def crr_threshold(rel):
    return max(CRR_MIN_FACTOR, round((CRR_SIGMAS * rel) ** 2, 4)) if np.isfinite(rel) else CRR_MIN_FACTOR


def page_classify():
    need("files", msg="Load your data first (**Data** in the sidebar).")
    s = settings()
    st.header("Step 2: Find the diads and sort the spectra into groups")
    st.markdown("A quick fit finds the diads, hot bands and ¹³C peak in each spectrum. Spectra are then sorted "
                "into **weak**, **medium** and **strong** groups, which are fitted with different settings in step 3.")

    left, right = st.columns([1, 1.6], gap="large")
    with left:
        st.subheader("Diad spectra")
        c1, c2 = st.columns(2)
        inc = c1.text_input("File names contain", "", key="d_inc", help="Leave empty for all spectra.")
        exc = c2.text_input("But not", "Ne, NE, Si, nodiad, Spectrum, no_diad", key="d_exc")
        diad_files = select_names(ss.files, inc, exc)
        st.caption(f"{len(diad_files)} diad spectra selected.")
        if not diad_files:
            st.stop()
        with st.expander("Peak identification"):
            c1, c2, c3 = st.columns(3)
            id_kw = dict(prominence=c1.number_input("Prominence", value=12.0, key="d_prom"),
                         width=c2.number_input("Width", value=1.0, key="d_width"),
                         height=c3.number_input("Height", value=1.0, key="d_height"))
            ex = parse_ranges(st.text_input("Exclude ranges (cm⁻¹)", "", key="d_ex"))
            id_cfg = pf.diad_id_config(exclude_range1=ex[0] if ex else None,
                                       exclude_range2=ex[1] if len(ex) > 1 else None, **id_kw)
        with st.expander("Cosmic ray filter"):
            use_crr = st.checkbox("Remove cosmic rays", value=True, key="d_crr",
                                  help="Cleaned copies (name_CRR_DiadFit) are fitted instead of spectra with rays.")
            how = st.radio("Threshold", ["Automatic (from the noise)", "Manual"], horizontal=True, key="d_crr_how",
                           help="The filter flags pixels that jump relative to their neighbours. Noisier spectra "
                                "(relative to their counts) need a higher threshold, or noise is removed as rays.")
            c1, c2, c3 = st.columns(3)
            if how.startswith("Automatic"):
                rel = relative_noise(spectra_path(), tuple(diad_files[:20]), s["filetype"])
                auto = crr_threshold(rel)
                c1.metric("Pass 1 factor", f"{auto:.4f}")
                c2.metric("Pass 2 factor", f"{auto:.4f}")
                st.caption(f"Pixel-to-pixel noise is {100 * rel:.2f}% of the counts (median of up to 20 spectra), so "
                           f"the threshold is ({CRR_SIGMAS}× noise)² = {auto:.4f}, and never below "
                           f"{CRR_MIN_FACTOR} (the Example 1a value)." if np.isfinite(rel) else
                           f"Could not measure the noise; using {auto:.4f}.")
                crr_kw = dict(dynfact=auto, dynfact_2=auto)
            else:
                crr_kw = dict(dynfact=c1.number_input("Intensity factor, pass 1", value=0.001, step=0.0005,
                                                       format="%.4f", key="d_dyn1"),
                              dynfact_2=c2.number_input("Intensity factor, pass 2", value=0.001, step=0.0005,
                                                         format="%.4f", key="d_dyn2"))
            crr_kw["n"] = int(c3.number_input("Neighbouring pixels", value=1, step=1, key="d_n"))
            crr_ex = parse_ranges(st.text_input("Ranges to leave alone (cm⁻¹)", "1100-1200", key="d_crr_ex",
                                                help="E.g. secondary peaks."))

    with right:
        st.subheader("Check one spectrum")
        test_file = st.selectbox("Spectrum", diad_files, key="d_test")
        try:
            (peaks, diad, _), figs, _ = call(pf.identify_diad_peaks, config=id_cfg, path=spectra_path(),
                                             filename=test_file, filetype=s["filetype"], plot_figure=True)
        except Exception as e:
            st.error(f"Could not read {test_file}: {type(e).__name__}: {e}")
            st.stop()
        show_figs(figs)

    st.divider()
    if st.button(f"Find peaks in all {len(diad_files)} spectra", type="primary"):
        with st.spinner(f"Finding peaks in {len(diad_files)} spectra..."):
            try:
                (fp, data_y), _, _ = call(pf.loop_approx_diad_fits, spectra_path=spectra_path(), config=id_cfg,
                                          Diad_Files=diad_files, filetype=s["filetype"], plot_figure=False)
                crr_figs, n_rays = [], 0
                if use_crr:
                    diad_peaks = fp[["Diad1_pos", "Diad2_pos", "HB1_pos", "HB2_pos", "C13_pos"]]
                    (_, fp_crr), crr_figs, _ = call(
                        _crr.filter_raysinloop, Diad_files=fp["filename"], spectra_path=spectra_path(),
                        exclude_ranges=[tuple(r) for r in crr_ex], fit_params=fp, diad_peaks=diad_peaks,
                        plot_rays="rays_only", export_cleanspec=True, save_fig="rays_only",
                        filetype=s["filetype"], **crr_kw)
                    n_rays = int(fp_crr["filename"].str.contains("_CRR_DiadFit").sum())
                    fp = fp_crr
            except Exception as e:
                st.error(f"Peak finding failed: {type(e).__name__}: {e}")
                st.stop()
        ss.d_fit_params, ss.d_data_y, ss.d_x = fp.reset_index(drop=True), data_y, diad[:, 0]
        ss.d_crr_out = (n_rays, crr_figs)
        for k in ("groups", "fits", "final"):
            ss.pop(k, None)

    if "d_fit_params" not in ss:
        st.stop()
    grouping_section()


def grouping_section():
    fp, data_y, x = ss.d_fit_params, ss.d_data_y, ss.d_x
    n_rays, crr_figs = ss.d_crr_out
    if n_rays:
        with st.expander(f"Cosmic rays removed from {n_rays} spectra"):
            show_figs(crr_figs)
    with st.expander("Peak parameters of all spectra"):
        _, figs, _ = call(pf.plot_peak_params, fit_params=fp, x_param="Diad1_pos", y1_param="approx_split",
                          y2_param="Diad1_abs_prom", y3_param="C13_abs_prom", y4_param="Diad1_prom/std_betweendiads",
                          fill_na=0)
        half, _ = st.columns(2)  # this figure is large; show it at about half the page width
        with half:
            show_figs(figs)

    st.subheader("Keep and group")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Discard** spectra outside these limits")
        split_lim = pair("Approximate splitting (cm⁻¹)", (101, 108), "g_split")
        min_prom = st.number_input("Minimum diad 1 prominence", value=10.0, key="g_minprom")
    (filt, data_filt, disc, _), _, _ = call(pf.filter_splitting_prominence, fit_params=fp, data_y_all=data_y,
                                            x_cord=x, splitting_limits=list(split_lim), lower_diad1_prom=min_prom)
    filt = filt.reset_index(drop=True)
    with c2:
        st.markdown("**Group** spectra by one parameter")
        params = [c for c in GROUP_PARAMS if c in filt.columns]
        param = st.selectbox("Parameter", params, format_func=lambda c: GROUP_PARAMS[c][0], key="g_param")
        label, preset, high_strong = GROUP_PARAMS[param]
        vals = pd.to_numeric(filt[param], errors="coerce").to_numpy(dtype=float)
        if preset is None:  # no standard values: start at the data's terciles
            fin = vals[np.isfinite(vals)]
            preset = tuple(float(np.round(np.percentile(fin, q), 3)) for q in (33, 67)) if len(fin) else (0.0, 1.0)
        high_strong = st.checkbox("Higher values = stronger diads", value=high_strong, key=f"g_dir_{param}",
                                  help="Untick for parameters where high values mean weak diads (e.g. diad 1 position).")
        a, b = st.columns(2)
        lo = a.number_input("Boundary 1", value=float(preset[0]), key=f"g_lo_{param}", format="%.4g")
        hi = b.number_input("Boundary 2", value=float(preset[1]), key=f"g_hi_{param}", format="%.4g")
        if lo > hi:
            st.error("Boundary 1 must be below boundary 2.")
            st.stop()
        if high_strong:
            st.caption(f"**Weak** < {lo:g} ≤ **Medium** < {hi:g} ≤ **Strong**. Spectra with no value are weak.")
        else:
            st.caption(f"**Strong** < {lo:g} ≤ **Medium** < {hi:g} ≤ **Weak**. Spectra with no value are weak.")
    if high_strong:
        group = np.where(vals >= hi, "Strong", np.where(vals >= lo, "Medium", "Weak"))
    else:
        group = np.where(vals < lo, "Strong", np.where(vals < hi, "Medium", "Weak"))
    group = np.where(np.isfinite(vals), group, "Weak")
    pts = pd.DataFrame({"n": range(1, len(vals) + 1), "value": vals, "Group": group, "file": filt["filename"]})
    pts = pts[np.isfinite(pts["value"])]
    if len(pts):
        dots = alt.Chart(pts).mark_point(filled=True, size=50).encode(
            x=alt.X("n:Q", title="Spectrum"), y=alt.Y("value:Q", title=label, scale=alt.Scale(zero=False)),
            color=alt.Color("Group:N", scale=alt.Scale(domain=list(GROUPS), range=["#d62728", "#1f77b4", "#2ca02c"]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["file", alt.Tooltip("value:Q", format=".4g"), "Group"])
        rules = alt.Chart(pd.DataFrame({"y": [lo, hi]})).mark_rule(strokeDash=[4, 4], color="#555").encode(y="y:Q")
        st.altair_chart((dots + rules).properties(height=220).interactive(), width="stretch")
    groups = {g: filt[group == g].reset_index(drop=True) for g in GROUPS}
    ss.groups, ss.discarded = groups, disc
    stale = [g for g, f in ss.get("fits", {}).items()  # fit outputs drop the extension, so compare base names
             if set(map(base_name, f["filename"])) != set(map(base_name, groups[g]["filename"]))]
    for g in stale:  # the group changed since it was fitted
        del ss.fits[g]
        ss.pop("final", None)
    if stale:
        st.info(f"The {', '.join(stale)} group changed, so its step 3 fits were cleared. Fit it again.")

    m = st.columns(4)
    for col, g in zip(m, GROUPS):
        col.metric(g, len(groups[g]))
    m[3].metric("Discarded", len(disc))
    # an empty group must be an empty array, not None: plot_diad_groups calls len() on each
    arrs = {f"{g}_np": data_filt[:, group == g] if (group == g).any() else np.empty((0, 0)) for g in GROUPS}
    _, figs, _ = call(pf.plot_diad_groups, x_cord=x, y_fig_scale=0.5, **arrs)
    show_figs(figs)
    table = pd.concat([filt[["filename"]].assign(Group=group), disc[["filename"]].assign(Group="Discarded")])
    with st.expander("Spectra by group"):
        st.dataframe(table, hide_index=True)
    st.success(f"Next: **{STEPS[3]}**.")


# Parameters offered for grouping: column -> (label, default boundaries or None, higher = stronger)
GROUP_PARAMS = {
    "Diad1_prom/std_betweendiads": ("Diad 1 prominence / noise", (100.0, 1000.0), True),
    "Av_Diad_prom/std_betweendiads": ("Average diad prominence / noise", (100.0, 1000.0), True),
    "Diad1_abs_prom": ("Diad 1 prominence (counts)", None, True),
    "Diad2_abs_prom": ("Diad 2 prominence (counts)", None, True),
    "Mean_Diad_HB_Valley_prom": ("Mean diad-hot band valley prominence", None, True),
    "HB2_abs_prom": ("Hot band 2 prominence (counts)", None, True),
    "Diad1_pos": ("Diad 1 position (cm⁻¹)", None, False),
    "approx_split": ("Approximate splitting (cm⁻¹)", None, True),
}


# %% ----------------------------------------------------------------
# Step 3: fit diads

# Starting settings for each group, from Example 1a's Step3 notebook.
D1_DEFAULTS = {
    "Weak": dict(fit_peaks=2, fit_gauss=False, N_poly=2, lower=(1180, 1250), upper=(1300, 1350), sigma=0.6, y_base=100),
    "Medium": dict(fit_peaks=2, fit_gauss=False, N_poly=2, lower=(1180, 1240), upper=(1315, 1350), sigma=0.6, y_base=100),
    "Strong": dict(fit_peaks=2, fit_gauss=True, N_poly=1, lower=(1180, 1220), upper=(1330, 1350), sigma=0.6, y_base=1000),
}
D2_DEFAULTS = {
    "Weak": dict(fit_peaks=2, fit_gauss=False, N_poly=1, lower=(1310, 1360), upper=(1430, 1480), sigma=0.4, y_base=100),
    "Medium": dict(fit_peaks=3, fit_gauss=True, N_poly=2, lower=(1310, 1350), upper=(1440, 1470), sigma=1.0, y_base=100),
    "Strong": dict(fit_peaks=3, fit_gauss=True, N_poly=2, lower=(1310, 1340), upper=(1440, 1470), sigma=1.0, y_base=1000),
}
# Quick peak fitting (Quick_Peak_fitting notebook): one set of settings for all spectra
D1_DEFAULTS["Quick"] = dict(D1_DEFAULTS["Medium"])
D2_DEFAULTS["Quick"] = dict(D2_DEFAULTS["Medium"])


def diad_settings(g, which):
    """Settings form for diad 1 or 2 of group g. Returns a function of one spectrum's row -> config."""
    d = (D1_DEFAULTS if which == 1 else D2_DEFAULTS)[g]
    k = f"f_{g}_{which}_"
    c1, c2, c3 = st.columns(3)
    model = c1.selectbox("Peak shape", ["PseudoVoigtModel", "VoigtModel"], key=k + "model")
    peaks = c2.selectbox("Peaks", [1, 2] if which == 1 else [1, 2, 3], index=d["fit_peaks"] - 1, key=k + "peaks",
                         help="1: diad only; 2: plus hot band" + ("; 3: plus ¹³C" if which == 2 else "") + ".")
    gauss = c3.checkbox("Gaussian background peak", value=d["fit_gauss"], key=k + "gauss",
                        help="For the broad feature under strong diads. Its starting height is 2× the hot band prominence.")
    lower = pair("Background, lower window (cm⁻¹)", d["lower"], k + "lower")
    upper = pair("Background, upper window (cm⁻¹)", d["upper"], k + "upper")
    c1, c2, c3 = st.columns(3)
    n_poly = int(c1.number_input("Background order", value=d["N_poly"], min_value=0, max_value=5, step=1, key=k + "npoly"))
    sigma = c2.number_input("Diad σ (start)", value=d["sigma"], step=0.1, key=k + "sigma")
    y_base = c3.number_input("y range, baseline plot", value=float(d["y_base"]), key=k + "ybase")
    c1, c2 = st.columns(2)
    x_res = c1.number_input("x range, residual plot", value=10.0 if which == 1 else 30.0, key=k + "xres")
    x_base = c2.number_input("x range, baseline plot", value=30.0, key=k + "xbase")
    common = dict(model_name=model, fit_peaks=peaks, fit_gauss=gauss, diad_sigma=sigma, x_range_residual=x_res,
                  x_range_baseline=x_base, y_range_baseline=y_base, **DIAD_SAVE_DPI)
    n = str(which)

    def config(row, win=None):
        """win: optional (lower, upper) background windows for this spectrum only."""
        lo_w, up_w = (list(win[0]), list(win[1])) if win else (list(lower), list(upper))
        kw = dict(common, gauss_amp=2 * row[f"HB{n}_abs_prom"], HB_prom=row[f"HB{n}_abs_prom"],
                  diad_prom=row[f"Diad{n}_abs_prom"])
        if which == 1:
            return pf.diad1_fit_config(N_poly_bck_diad1=n_poly, lower_bck_diad1=lo_w, upper_bck_diad1=up_w, **kw)
        return pf.diad2_fit_config(N_poly_bck_diad2=n_poly, lower_bck_diad2=lo_w, upper_bck_diad2=up_w,
                                   C13_prom=row["C13_abs_prom"], **kw)
    return config


def _fit_diads(path, filetype, prefix, row, c1, c2, id_cfg, plot):
    d1, f1, _ = call(pf.fit_diad_1_w_bck, _dpi=70, config1=c1, config2=id_cfg, path=path,
                     filename=row["filename"], filetype=filetype, plot_figure=plot, close_figure=False,
                     Diad_pos=row["Diad1_pos"], HB_pos=row["HB1_pos"])
    # close_figure=False: call() collects and closes the figures (and close_figure=True with plot_figure=False
    # fails in fit_diad_2_w_bck)
    d2, f2, _ = call(pf.fit_diad_2_w_bck, _dpi=70, config1=c2, config2=id_cfg, path=path,
                     filename=row["filename"], filetype=filetype, plot_figure=plot, close_figure=False,
                     Diad_pos=row["Diad2_pos"], HB_pos=row["HB2_pos"], C13_pos=row["C13_pos"])
    data, _, _ = call(pf.combine_diad_outputs, filename=row["filename"], prefix=prefix, Diad1_fit=d1,
                      Diad2_fit=d2, path=path)
    return data, [f1, f2]  # figures of diad 1 and of diad 2


@st.cache_data(max_entries=48, show_spinner=False)
def _fit_diads_cached(path, filetype, prefix, row, c1, c2, id_cfg, mtime, fmt=2):
    """Fit with figures, cached on the spectrum and all settings (mtime only keys the cache; fmt is the output
    format version: 2 = figures split per diad)."""
    data, parts = _fit_diads(path, filetype, prefix, row, c1, c2, id_cfg, plot=True)
    return data, parts


def fit_one(row, cfg1, cfg2, id_cfg, plot, win1=None, win2=None):
    """win1, win2: optional per-spectrum background windows ((lower), (upper)) for diad 1 and diad 2."""
    s = settings()
    c1, c2 = cfg1(row, win1), cfg2(row, win2)
    if plot:
        mtime = os.path.getmtime(os.path.join(spectra_path(), row["filename"]))
        return _fit_diads_cached(spectra_path(), s["filetype"], s["prefix"], row, c1, c2, id_cfg, mtime)
    return _fit_diads(spectra_path(), s["filetype"], s["prefix"], row, c1, c2, id_cfg, plot=False)


def _ov_key(g, which, fname):
    """Session-state prefix for one spectrum's own background windows (set by dragging in the review)."""
    return f"ov_{g}_{which}_{fname}_"


def spectrum_windows(g, which, fname):
    """(lower, upper, custom): this spectrum's own windows if it has them, otherwise the group's."""
    d = (D1_DEFAULTS if which == 1 else D2_DEFAULTS)[g]
    gk, ok = f"f_{g}_{which}_", _ov_key(g, which, fname)
    out, custom = [], False
    for part in ("lower", "upper"):
        grp_w = (ss.get(gk + part + "_lo", d[part][0]), ss.get(gk + part + "_hi", d[part][1]))
        if ok + part + "_lo" in ss:
            custom = True
            out.append((ss[ok + part + "_lo"], ss[ok + part + "_hi"]))
        else:
            out.append(grp_w)
    return out[0], out[1], custom


def _reset_spectrum_windows(g, fname):
    for which in (1, 2):
        ok = _ov_key(g, which, fname)
        for k in [k for k in ss.keys() if isinstance(k, str) and k.startswith(ok)]:
            del ss[k]


def page_fit():
    need("groups", msg=f"Sort the spectra into groups first (**{STEPS[2]}**).")
    st.header("Step 3: Fit the diads")
    st.markdown("Each group is fitted with its own settings, starting from those in the Example 1a notebook. "
                "Fit the whole group with these settings, then step through the results and tweak any fit by "
                "dragging its background windows. Fit every group that has spectra.")
    ss.setdefault("fits", {})
    counts = {g: len(ss.groups[g]) for g in GROUPS}
    labels = {g: f"{g} ({counts[g]}){' ✓' if g in ss.fits else ''}" for g in GROUPS}
    group_opts = [x for x in GROUPS if counts[x]]
    _clean_radio_state("f_group", group_opts)
    g = _clean_choice(st.radio("Group", group_opts, format_func=labels.get, horizontal=True, key="f_group"),
                      group_opts)
    if g is None:
        st.warning("No spectra in any group.")
        st.stop()
    grp = ss.groups[g]
    fnames = list(grp["filename"])

    fit_group_ui(g, grp, ss.fits, "final")

    left_over = [x for x in GROUPS if counts[x] and x not in ss.fits]
    if left_over:
        st.info(f"Still to fit: {', '.join(left_over)}. Then go to **{STEP_COMBINE}** "
                f"(or **{STEPS[4]}** first, for SO₂ or carbonate peaks).")
    else:
        st.success(f"All groups fitted. Next: **{STEP_COMBINE}**, or **{STEPS[4]}** for SO₂ or carbonate peaks.")


def fit_group_ui(g, grp, store, final_key, word="group"):
    """Settings, example fit, fit-all and review for one set of spectra. Fits go in store[g]; final_key is the
    session-state result cleared when they change. word: "group" (step 3) or "all" (quick peak fitting)."""
    fnames = list(grp["filename"])
    left, right = st.columns([1, 1.6], gap="large")
    with left:
        st.subheader("Fit settings" if word == "all" else "Group settings")
        ex = parse_ranges(st.text_input("Exclude ranges (cm⁻¹)", "1308-1309", key=f"f_{g}_ex",
                                        help="Ignored when finding peaks, e.g. a spike or secondary peak."))
        id_cfg = pf.diad_id_config(exclude_range1=ex[0] if ex else None, exclude_range2=ex[1] if len(ex) > 1 else None)
        try:  # tracked tabs (newer Streamlit): the example on the right shows only the open diad
            tab1, tab2 = st.tabs(["Diad 1 (~1285 cm⁻¹)", "Diad 2 (~1388 cm⁻¹)"], key=f"f_{g}_tab", on_change="rerun")
        except TypeError:
            tab1, tab2 = st.tabs(["Diad 1 (~1285 cm⁻¹)", "Diad 2 (~1388 cm⁻¹)"])
        try:
            ex_xy = pf.get_data(path=spectra_path(), filename=fnames[0], filetype=settings()["filetype"])
        except Exception:
            ex_xy = None
        for which, tab in ((1, tab1), (2, tab2)):
            with tab:
                cfg = diad_settings(g, which)
                if which == 1:
                    cfg1 = cfg
                else:
                    cfg2 = cfg
                if ex_xy is not None:
                    d = (D1_DEFAULTS if which == 1 else D2_DEFAULTS)[g]
                    k = f"f_{g}_{which}_"
                    lo_w = (ss.get(k + "lower_lo", d["lower"][0]), ss.get(k + "lower_hi", d["lower"][1]))
                    up_w = (ss.get(k + "upper_lo", d["upper"][0]), ss.get(k + "upper_hi", d["upper"][1]))
                    st.markdown(f"<small>Drag the {'shared' if word == 'all' else 'group' + chr(39) + 's'} background "
                                f"windows (shown on {fnames[0]}); they apply "
                                f"to all {'' if word == 'all' else 'the group' + chr(39) + 's '}spectra.</small>", unsafe_allow_html=True)
                    window_picker(ex_xy, {f"Diad {which}: lower": (k + "lower", lo_w),
                                          f"Diad {which}: upper": (k + "upper", up_w)},
                                  f"grp_{g}_{which}", x_range=(lo_w[0] - 30, up_w[1] + 30), y_to_peak=True)
        show_diad = 2 if getattr(tab2, "open", None) else 1

    def own_bck(f):
        return any(spectrum_windows(g, w, f)[2] for w in (1, 2))

    def windows_of(f):
        l1, u1, _ = spectrum_windows(g, 1, f)
        l2, u2, _ = spectrum_windows(g, 2, f)
        return (l1, u1), (l2, u2)

    with right:
        st.subheader("1. Fit all spectra")
        st.caption(f"Uses the {'' if word == 'all' else 'group '}settings on the left (and any background windows you have tweaked for "
                   "individual spectra). Run it again after changing the group settings.")
        if st.button(f"Fit all {len(grp)} {'' if word == 'all' else g.lower() + ' '}spectra", type="primary"):
            bar = st.progress(0.0, text="Fitting...")
            rows, failed = [], []
            for j in range(len(grp)):
                row = grp.iloc[j]
                f = row["filename"]
                w1, w2 = windows_of(f)
                try:
                    d = fit_one(row, cfg1, cfg2, id_cfg, plot=False, win1=w1, win2=w2)[0]
                    rows.append(d.assign(Own_background=own_bck(f), source_file=f))
                except Exception as e:
                    failed.append(f"{f}: {type(e).__name__}: {e}")
                bar.progress((j + 1) / len(grp), text=f"Fitting {f} ({j + 1}/{len(grp)})")
            bar.empty()
            store[g] = pd.concat(rows).reset_index(drop=True) if rows else pd.DataFrame()
            ss[f"failed_{g}"] = failed
            ss.pop(final_key, None)
        if g not in store:
            st.info("Fit the group to see the results and step through the fits.")

        # Example: the first spectrum fitted with the current group settings, to tune them before fitting all
        row0 = grp.iloc[0]
        st.markdown(f"**Example fit: {row0['filename']}** (first spectrum, current settings)")
        try:
            with st.spinner("Fitting example..."):
                ex_data, ex_parts = fit_one(row0, cfg1, cfg2, id_cfg, plot=True)  # group windows
            m1, m2, m3 = st.columns(3)
            m1.metric("Splitting", f"{ex_data['Splitting'].iloc[0]:.3f} cm⁻¹")
            m2.metric("1σ", f"{ex_data['Split_σ'].iloc[0]:.4f}")
            m3.metric(f"Diad {show_diad} residual", f"{ex_data[f'Diad{show_diad}_Residual'].iloc[0]:.1f}")
            st.caption(f"Showing diad {show_diad}: switch with the Diad 1 / Diad 2 tabs on the left.")
            show_figs(ex_parts[show_diad - 1])
        except Exception as e:
            st.error(f"Example fit failed: {type(e).__name__}: {e}. Adjust the group settings.")

    if g in store:
        review_fits(g, grp, fnames, cfg1, cfg2, id_cfg, own_bck, windows_of, store, final_key, word)


def review_fits(g, grp, fnames, cfg1, cfg2, id_cfg, own_bck, windows_of, store=None, final_key="final", word="group"):
    """Results of the group fit, plus a viewer to step through the fits and tweak each spectrum's background."""
    store = ss.fits if store is None else store
    res = store[g]
    st.divider()
    for msg in ss.get(f"failed_{g}", []):
        st.warning(f"Not fitted: {msg}")
    st.subheader(f"2. Results: {len(res)} fits" + ("" if word == "all" else f" ({g.lower()} group)"))
    sel_key = f"f_{g}_view"
    # the selector holds the file name (an int index can come back as a string from the widget)
    if ss.get(sel_key) not in fnames:
        ss[sel_key] = fnames[0]

    if len(res):
        src = res["source_file"] if "source_file" in res else res["filename"]
        n_of = {f: j for j, f in enumerate(fnames)}
        ch = res.assign(n=[n_of.get(f, -1) + 1 for f in src], file=list(src))

        def pick():
            sel = (ss.get(f"f_{g}_chart") or {}).get("selection", {}).get("pick", [])
            if sel and "n" in sel[0]:
                ss[sel_key] = fnames[int(sel[0]["n"]) - 1]

        point = alt.selection_point(name="pick", fields=["n"], on="click")
        chart = alt.Chart(ch).mark_point(filled=True, size=70).encode(
            x=alt.X("n:Q", title="Spectrum"), y=alt.Y("Splitting:Q", title="Splitting (cm⁻¹)", scale=alt.Scale(zero=False)),
            color=alt.condition("datum.Own_background", alt.value("#d62728"), alt.value("#1f77b4")),
            tooltip=["file", alt.Tooltip("Splitting:Q", format=".3f"), alt.Tooltip("Split_σ:Q", format=".4f")]
        ).add_params(point).properties(height=240)
        st.altair_chart(chart, width="stretch", key=f"f_{g}_chart", on_select=pick, selection_mode="pick")
        st.caption("Click a point to open that fit below. Red: spectra with their own background windows.")
        cols = [c for c in ("filename", "Own_background", "Splitting", "Split_σ", "Diad1_Voigt_Cent",
                            "Diad2_Voigt_Cent", "Diad1_Residual", "Diad2_Residual", "HB1_Cent", "HB2_Cent",
                            "C13_Cent") if c in res]
        with st.expander("Table of fits"):
            st.dataframe(res[cols], hide_index=True)
        st.download_button(f"Download {g.lower()} fits (Excel)",
                           to_excel({f"{g}_Diads": res.drop(columns=["source_file"], errors="ignore")}),
                           file_name=f"{g}_Diads.xlsx")

    st.subheader("3. Step through the fits")

    def go(d):
        cur = fnames.index(ss[sel_key]) if ss.get(sel_key) in fnames else 0
        ss[sel_key] = fnames[(cur + d) % len(fnames)]

    c0, c1, c2, c3 = st.columns([0.5, 0.5, 6, 1.5], vertical_alignment="bottom")
    c0.button("◀", key=f"f_{g}_prev", on_click=go, args=(-1,), help="Previous spectrum")
    c1.button("▶", key=f"f_{g}_next", on_click=go, args=(1,), help="Next spectrum")
    sel = c2.selectbox("Spectrum", fnames, key=sel_key,
                       format_func=lambda f: f"{f}{'  (own background)' if own_bck(f) else ''}")
    i = fnames.index(sel)
    c3.caption(f"{i + 1} of {len(grp)}")
    row = grp.iloc[i]
    fname = row["filename"]
    w1, w2 = windows_of(fname)

    fig_col, win_col = st.columns([1.3, 1], gap="large")
    with fig_col:
        try:
            with st.spinner("Fitting..."):
                data, parts = fit_one(row, cfg1, cfg2, id_cfg, plot=True, win1=w1, win2=w2)
                figs = parts[0] + parts[1]
        except Exception as e:
            st.error(f"Fit failed: {type(e).__name__}: {e}. Try moving the background windows.")
            data, figs = None, []
        if data is not None:
            # keep the results table in step with what is shown here (e.g. after dragging a window)
            data = data.assign(Own_background=own_bck(fname), source_file=fname)
            src = res["source_file"] if "source_file" in res else pd.Series([], dtype=object)
            hit = np.flatnonzero(src.to_numpy() == fname) if len(res) else []
            if len(hit):
                old = res.iloc[hit[0]]
                if (abs(float(old["Splitting"]) - float(data["Splitting"].iloc[0])) > 1e-12
                        or bool(old.get("Own_background")) != own_bck(fname)):
                    upd = res.copy()
                    for c in data.columns:
                        if c in upd.columns:
                            upd.at[upd.index[hit[0]], c] = data[c].iloc[0]
                    store[g] = upd
                    ss.pop(final_key, None)
                    st.rerun()
            m1, m2, m3 = st.columns(3)
            m1.metric("Splitting", f"{data['Splitting'].iloc[0]:.3f} cm⁻¹")
            m2.metric("1σ", f"{data['Split_σ'].iloc[0]:.4f}")
            m3.metric("Residuals", f"{data['Diad1_Residual'].iloc[0]:.1f} / {data['Diad2_Residual'].iloc[0]:.1f}")
            # diad 1 and diad 2 figures side by side, about half size, so the fit and the windows fit on one screen
            for col, fig in zip(st.columns(max(len(figs), 1)), figs):
                col.image(fig, width="stretch")
    with win_col:
        st.markdown("**Background windows for this spectrum**")
        st.caption("Drag a box, or its edge, to refit this spectrum only; the results above update. "
                   + ("This spectrum has its own windows." if own_bck(fname) else "Using the group's windows."))
        try:
            spec_xy = pf.get_data(path=spectra_path(), filename=fname, filetype=settings()["filetype"])
        except Exception as e:
            spec_xy = None
            st.caption(f"Could not read the spectrum for this plot: {e}")
        if spec_xy is not None:
            for which, label, (lo_w, up_w) in ((1, "Diad 1", w1), (2, "Diad 2", w2)):
                ok = _ov_key(g, which, fname)
                st.markdown(f"<small>{label}</small>", unsafe_allow_html=True)
                window_picker(spec_xy, {f"{label}: lower": (ok + "lower", lo_w), f"{label}: upper": (ok + "upper", up_w)},
                              f"rv_{g}_{which}_{i}", x_range=(lo_w[0] - 30, up_w[1] + 30), y_to_peak=True)
        st.button("Reset to group windows" if word == "group" else "Reset to the shared windows", key=f"f_{g}_reset", disabled=not own_bck(fname),
                  on_click=_reset_spectrum_windows, args=(g, fname))


# %% ----------------------------------------------------------------
# Step 3b (optional): secondary peaks, e.g. SO2 and carbonate (Step3b notebook)

# Starting settings from the Step3b notebook
SECONDARY = {
    "SO2": dict(label="SO₂ (~1151 cm⁻¹)", cent=1150.0, xlim_peaks=(1145, 1155), xlim_plot=(1130, 1180),
                method="Scipy find_peaks", prominence=20.0, height=20.0, width=1.0, threshold=1.0, min_prom=10.0,
                model="Spline", lower=(1110, 1130), upper=(1190, 1200), x_range_bck=20.0, n_poly=1, int_cut_off=0.05),
    "Carb": dict(label="Carbonate (~1090 cm⁻¹)", cent=1090.0, xlim_peaks=(1070, 1100), xlim_plot=(1050, 1150),
                 method="Scipy find_peaks", prominence=10.0, height=10.0, width=1.0, threshold=1.0, min_prom=30.0,
                 model="Spline", lower=(1050, 1070), upper=(1120, 1150), x_range_bck=50.0, n_poly=2,
                 int_cut_off=0.05),
}
SEC_MODELS = ["Spline", "GaussianModel", "VoigtModel", "PseudoVoigtModel"]
GENERIC_DPI = ({"dpi": 40} if "dpi" in inspect.signature(pf.fit_generic_peak).parameters else {})


def page_secondary():
    need("files", msg="Load your data first (**Data** in the sidebar).")
    s = settings()
    st.header("Step 3b (optional): Secondary peaks")
    st.markdown("Find and fit secondary peaks such as SO₂ and carbonate in vapour bubbles and fluid inclusions "
                "(the Step3b notebook). Find which spectra have the peak, check one fit, then fit them all. "
                f"The results are added to the export in **{STEP_COMBINE}**.")
    c1, c2 = st.columns(2)
    inc = c1.text_input("File names contain", "", key="s_inc", help="Leave empty for all spectra.")
    exc = c2.text_input("But not", "Ne, NE, Si, nodiad, Spec, CRR, secphase", key="s_exc")
    files = select_names(ss.files, inc, exc)
    st.caption(f"{len(files)} spectra selected.")
    if not files:
        st.stop()
    ss.setdefault("sec_fits", {})
    tabs = st.tabs([SECONDARY[n]["label"] for n in SECONDARY])
    for tab, name in zip(tabs, SECONDARY):
        with tab:
            secondary_section(name, files, s)


def _apply_stack_picks(k, chart_key, auto):
    """Component callback: store the spectra ticked in the stacked-spectra picker."""
    res = ss.get(chart_key)
    vals = getattr(res, "picks", None)
    if vals is None and isinstance(res, dict):
        vals = res.get("picks")
    if not vals:
        return
    ss[k + "override"] = {v["name"]: bool(v["fit"]) for v in vals if bool(v["fit"]) != auto.get(v["name"])}
    ss[k + "nonce"] = ss.get(k + "nonce", 0) + 1  # rebuild the list view to match


def _set_sec_picks(k, override):
    ss[k + "override"] = dict(override)
    ss[k + "nonce"] = ss.get(k + "nonce", 0) + 1  # fresh checklist so it shows the new selection


def secondary_section(name, files, s):
    d = SECONDARY[name]
    k = f"s_{name}_"
    left, right = st.columns([1, 1.6], gap="large")
    with left:
        st.subheader("1. Find the peak")
        method = st.radio("Method", ["Scipy find_peaks", "Prominence filter"], horizontal=True, key=k + "method",
                          help="find_peaks works well for sharp peaks such as SO₂; the prominence filter can "
                               "work better for broader carbonate peaks.")
        xp = pair("Look for the peak between (cm⁻¹)", d["xlim_peaks"], k + "xpk")
        xl = pair("Plot range (cm⁻¹)", d["xlim_plot"], k + "xpl")
        a, b = st.columns(2)
        prom = a.number_input("Prominence", value=d["prominence"], key=k + "prom")
        height = b.number_input("Height", value=d["height"], key=k + "height")
        a, b = st.columns(2)
        width = a.number_input("Width", value=d["width"], key=k + "width")
        thr = b.number_input("Threshold", value=d["threshold"], key=k + "thr")
        min_prom = st.number_input("Keep spectra with a peak prominence above", value=d["min_prom"], key=k + "minprom")
    try:
        with st.spinner("Searching the spectra..."):
            (peaks, x_all, y_all, _), figs, _ = call(
                pf.plot_secondary_peaks, _dpi=90, _figs=_stack_picker is None, Diad_Files=files, path=spectra_path(), filetype=s["filetype"],
                find_peaks_filter=method == "Scipy find_peaks", prominence_filter=method == "Prominence filter",
                xlim_peaks=list(xp), xlim_plot=list(xl), yscale=0.3, prominence=prom, height=height, width=width,
                threshold=thr)
    except Exception as e:
        st.error(f"Peak search failed: {type(e).__name__}: {e}")
        return
    peaks = peaks.reset_index(drop=True)
    prom_v = pd.to_numeric(peaks["prom"], errors="coerce").to_numpy()
    found = peaks["pos"].notna().to_numpy() & (prom_v > min_prom)
    auto = {f: bool(ok) for f, ok in zip(files, found)}
    ss.setdefault(k + "override", {})
    picks = {f: ss[k + "override"].get(f, a) for f, a in auto.items()}
    with_peak = [f for f in files if picks.get(f)]
    with right:
        st.subheader(f"{len(with_peak)} of {len(files)} spectra will be fitted")
        st.caption(f"{sum(auto.values())} were found automatically (yellow stars, prominence above the limit). "
                   + ("Click a spectrum, or the box by its name, to tick or untick it. Grey spectra are not fitted."
                      if _stack_picker is not None else "Tick or untick spectra in the list below the figure."))
        b1, b2, b3, _ = st.columns([1, 1, 1, 2])
        b1.button("Tick all", key=k + "all", on_click=_set_sec_picks, args=(k, {f: True for f in files}),
                  width="stretch")
        b2.button("Untick all", key=k + "none", on_click=_set_sec_picks, args=(k, {f: False for f in files}),
                  width="stretch")
        b3.button("Automatic", key=k + "auto", on_click=_set_sec_picks, args=(k, {}), width="stretch",
                  help="Go back to the automatic selection.")
    if _stack_picker is not None:
        # DiadFit returns only the last peak-search window as x_data, so read the full x axis from the first
        # spectrum (plot_secondary_peaks also assumes every spectrum shares it)
        x_all = np.asarray(pf.get_data(path=spectra_path(), filename=files[0], filetype=s["filetype"])[:, 0], float)
        in_plot = (x_all > xl[0]) & (x_all < xl[1])
        rows = []
        for i, f in enumerate(files):
            y = np.asarray(y_all[:, i], float)[in_plot]
            lo, diff = float(np.nanmin(y)), float(np.nanmax(y) - np.nanmin(y)) or 1.0
            star = None
            if i < len(peaks) and pd.notna(peaks["pos"].iloc[i]) and pd.notna(peaks["height"].iloc[i]):
                star = [float(peaks["pos"].iloc[i]), round((float(peaks["height"].iloc[i]) - lo) / diff + i, 4)]
            rows.append(dict(name=f, fit=bool(picks.get(f, False)), x=np.round(x_all[in_plot], 2).tolist(),
                             y=np.round((y - lo) / diff + i, 4).tolist(), mid=i + 0.35, star=star))
        longest = max(len(f) for f in files)
        data = dict(rows=rows, xrange=[float(xl[0]), float(xl[1])], band=[float(xp[0]), float(xp[1])],
                    refs=[dict(name=n_, x=x_, color=c_, dash=d_) for n_, x_, c_, d_ in _SEC_REFS
                          if xl[0] <= x_ <= xl[1]],
                    height=int(95 + 26 * len(files)), right=int(min(420, 40 + 7.2 * longest)))
        _stack_picker(data=data, key=k + "stack", on_picks_change=lambda: _apply_stack_picks(k, k + "stack", auto))
    else:
        show_figs(figs)
    with st.expander("List view", expanded=_stack_picker is None):
        table = pd.DataFrame({"Fit": [picks.get(f, False) for f in reversed(files)], "Spectrum": list(reversed(files)),
                              "Prominence": [prom_v[i] if i < len(prom_v) else np.nan
                                             for i in reversed(range(len(files)))]})
        sig = hash((tuple(files), tuple(auto.values()), ss.get(k + "nonce", 0)))
        edited = st.data_editor(
            table, key=f"{k}picks_{sig}", hide_index=True, width="stretch", height=38 + 35 * len(files),
            disabled=["Spectrum", "Prominence"],
            column_config={"Fit": st.column_config.CheckboxColumn("Fit?", width="small"),
                           "Prominence": st.column_config.NumberColumn(format="%.0f", width="small")})
        new_pick = dict(zip(edited["Spectrum"], edited["Fit"].astype(bool)))
        if new_pick != {f: picks.get(f, False) for f in files}:
            ss[k + "override"] = {f: v for f, v in new_pick.items() if v != auto.get(f)}
            st.rerun()
    with st.expander("Peak search results"):
        st.dataframe(peaks.assign(filename=files[:len(peaks)], auto=found,
                                  fit=[picks.get(f, False) for f in files[:len(peaks)]]), hide_index=True)
    if not with_peak:
        st.info("No spectra are selected. Tick some in the list, or adjust the search settings or the prominence limit.")
        return

    st.divider()
    left, right = st.columns([1, 1.6], gap="large")
    with left:
        st.subheader("2. Fit settings")
        model = st.selectbox("Peak model", SEC_MODELS, index=SEC_MODELS.index(d["model"]), key=k + "model",
                             help="Spline integrates the area down to a fraction of the peak height (cut-off below).")
        cent = st.number_input("Approximate peak position (cm⁻¹)", value=d["cent"], key=k + "cent")
        lower = pair("Background, lower window (cm⁻¹)", d["lower"], k + "lower")
        upper = pair("Background, upper window (cm⁻¹)", d["upper"], k + "upper")
        a, b = st.columns(2)
        n_poly = int(a.number_input("Background order", value=d["n_poly"], min_value=0, max_value=5, step=1,
                                    key=k + "npoly"))
        x_range_bck = b.number_input("x range, background plot", value=d["x_range_bck"], key=k + "xrb")
        cut = st.number_input("Spline cut-off (fraction of peak height)", value=d["int_cut_off"], step=0.01,
                              format="%.3f", key=k + "cut", disabled=model != "Spline")
    cfg = pf.generic_peak_config(name=name, lower_bck=list(lower), upper_bck=list(upper), cent=cent,
                                 x_range_bck=x_range_bck, N_poly_carb_bck=n_poly, N_peaks=1, model_name=model,
                                 int_cut_off=cut)
    with right:
        st.subheader("3. Check a fit")
        view = st.selectbox("Spectrum", with_peak, key=k + "view")
        try:
            with st.spinner("Fitting..."):
                one, figs, _ = call(pf.fit_generic_peak, _dpi=70, config=cfg, path=spectra_path(), filename=view,
                                    filetype=s["filetype"], plot_figure=True, **GENERIC_DPI)
            show_figs(figs)
            st.dataframe(one, hide_index=True)
        except Exception as e:
            st.error(f"Fit failed: {type(e).__name__}: {e}. Adjust the fit settings.")

    st.divider()
    st.subheader("4. Fit all")
    if st.button(f"Fit {name} in all {len(with_peak)} spectra", type="primary", key=k + "fitall"):
        rows, failed = [], []
        bar = st.progress(0.0, text="Fitting...")
        for j, f in enumerate(with_peak):
            try:
                out, _, _ = call(pf.fit_generic_peak, config=cfg, path=spectra_path(), filename=f,
                                 filetype=s["filetype"], plot_figure=False, **GENERIC_DPI)
                rows.append(out)
            except Exception as e:
                failed.append(f"{f}: {type(e).__name__}: {e}")
            bar.progress((j + 1) / len(with_peak), text=f"Fitting {f} ({j + 1}/{len(with_peak)})")
        bar.empty()
        ss.sec_fits[name] = pd.concat(rows).reset_index(drop=True) if rows else pd.DataFrame()
        ss[k + "failed"] = failed
        ss.pop("final", None)
    res = ss.sec_fits.get(name)
    if res is not None:
        for msg in ss.get(k + "failed", []):
            st.warning(f"Not fitted: {msg}")
        if len(res):
            a_col, h_col = f"Peak_Area_{name}", f"Peak_Height_{name}"
            if a_col in res and h_col in res:
                st.altair_chart(alt.Chart(res).mark_point(filled=True, size=60).encode(
                    x=alt.X(f"{a_col}:Q", title=f"Peak area ({name})"),
                    y=alt.Y(f"{h_col}:Q", title=f"Peak height ({name})"),
                    tooltip=["filename", alt.Tooltip(f"{a_col}:Q", format=".4g"), alt.Tooltip(f"{h_col}:Q", format=".4g")]
                ).properties(height=260).interactive(), width="stretch")
            st.dataframe(res, hide_index=True)
            st.download_button(f"Download {name} fits (Excel)", to_excel({f"{name}_Peak_fits": res}),
                               file_name=f"{name}_Peak_fits.xlsx", key=k + "dl")
            st.success(f"{len(res)} {name} fits. They are added to the results in **{STEP_COMBINE}**.")


# %% ----------------------------------------------------------------
# Step 4: combine and export

DENSIMETERS = {
    "None: corrected splitting only": None,
    "UC Berkeley (Ne lines 1117 and 1447)": ("ucb", "1117_1447"),
    "UC Berkeley (Ne lines 1220 and 1447)": ("ucb", "1220_1447"),
    "UC Berkeley (Ne lines 1220 and 1400)": ("ucb", "1220_1400"),
    "Cornell, CMASS": ("cornell", "CMASS"),
    "Cornell, CCMR": ("cornell", "CCMR"),
}


def page_combine():
    need("fits", msg=f"Fit the diads first (**{STEPS[3]}**).")
    if not ss.fits:
        st.info(f"Fit at least one group first (**{STEPS[3]}**).")
        st.stop()
    st.header("Step 4: Combine, correct and export")
    missing = [g for g in GROUPS if len(ss.groups[g]) and g not in ss.fits]
    if missing:
        st.warning(f"Not fitted yet: {', '.join(missing)}. Those spectra are left out.")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Ne correction")
        src = ["Model from step 1"] if "ne_model" in ss else []
        how = st.radio("Ne correction", src + ["Upload a model (.pkl)", "Single value"], label_visibility="collapsed")
        pkl, pref, err = None, None, None
        if how == "Model from step 1":
            pkl = ss.ne_model
        elif how.startswith("Upload"):
            up = st.file_uploader("Neon_corr_model.pkl", type=["pkl"],
                                  help="From step 1 of an earlier session. Only upload model files you made yourself.")
            if up is not None:
                pkl = os.path.join(out_path(), "uploaded_Ne_model.pkl")
                Path(pkl).write_bytes(up.getvalue())
        else:
            pref = st.number_input("Ne correction factor", value=0.998, step=0.0001, format="%.6f")
            err = st.number_input("1σ", value=0.0000025, step=0.0000005, format="%.7f")
    with c2:
        st.subheader("Densimeter")
        dens = DENSIMETERS[st.selectbox("Convert splitting to CO₂ density with", list(DENSIMETERS),
                                        help="Densimeters are specific to an instrument; only use the one for yours.")]
    if pkl is None and pref is None:
        st.info("Choose the Ne correction.")
        st.stop()

    for g, df in ss.fits.items():
        df.drop(columns=["source_file"], errors="ignore").to_excel(os.path.join(out_path(), f"{g}_Diads.xlsx"),
                                                                    index=False)
    ss.discarded.to_excel(os.path.join(out_path(), "Discarded_df.xlsx"), index=False)
    try:
        merged, _, _ = call(pf.merge_fit_files, path=out_path())
        merged = merged[merged["filename"].isin(pd.concat(ss.fits.values())["filename"])]  # fitted spectra only
        meta, no_meta = stitch_metadata(list(merged["filename"]))
        if meta is None:
            st.error("None of the fitted spectra has a metadata file, so the Ne correction cannot be applied.")
            st.stop()
        merged = merged.assign(name_for_matching=[base_name(f) for f in merged["filename"]])
        combo = merged.merge(meta.drop(columns=["filename"]), on="name_for_matching").reset_index(drop=True)
        kw = dict(df_combo=combo, Ne_pickle_str=pkl, pref_Ne=pref, Ne_err=err, CI_split=0.67, CI_neon=0.67)
        if dens is None:
            final = corrected_splitting(combo, pkl, pref, err)
        elif dens[0] == "ucb":
            final, _, _ = call(pf.calculate_density_ucb, Ne_line_combo=dens[1], temp="SupCrit", **kw)
        else:
            final, _, _ = call(pf.calculate_density_cornell, lab=dens[1], temp="SupCrit", **kw)
    except Exception as e:
        st.error(f"Could not combine the fits: {type(e).__name__}: {e}")
        st.stop()
    final = final.sort_values("sec since midnight").reset_index(drop=True) if "sec since midnight" in final else final
    for name, sec in (ss.get("sec_fits") or {}).items():  # step 3b, if run: add the secondary peak fits
        if len(sec) and "filename" in final:
            add = sec.assign(_m=[base_name(f) for f in sec["filename"]]).drop(columns=["filename"])
            add = add.drop_duplicates("_m")
            final = final.assign(_m=[base_name(f) for f in final["filename"]]).merge(add, on="_m", how="left")
            final = final.drop(columns=["_m"])
    ss.final = final
    if no_meta:
        st.warning(f"{len(no_meta)} fitted spectra have no usable metadata (no acquisition time), so they are "
                   f"left out: {', '.join(no_meta[:8])}{' ...' if len(no_meta) > 8 else ''}")

    st.subheader("Results")
    y = "Density g/cm3" if "Density g/cm3" in final else "Corrected_Splitting"
    m1, m2, m3 = st.columns(3)
    m1.metric("Spectra", len(final))
    m2.metric(f"Median {'density (g/cm³)' if y.startswith('Density') else 'corrected splitting (cm⁻¹)'}",
              f"{final[y].median():.4f}")
    chart = final.assign(**{"time (h)": final["sec since midnight"] / 3600})
    st.altair_chart(alt.Chart(chart).mark_point(filled=True, size=60).encode(
        x=alt.X("time (h):Q", title="Time (hours since midnight)", scale=alt.Scale(zero=False)),
        y=alt.Y(f"{y}:Q", title=y.replace("_", " "), scale=alt.Scale(zero=False)),
        tooltip=["filename", alt.Tooltip(f"{y}:Q", format=".4f"), alt.Tooltip("Splitting:Q", format=".3f")]
    ).properties(height=320).interactive(), width="stretch")
    key = [c for c in ("filename", "Splitting", "Split_σ", "Corrected_Splitting", "Corrected_Splitting_σ",
                       "Density g/cm3", "σ Density g/cm3", "Preferred D", "sec since midnight", "power (mW)") if c in final]
    st.dataframe(final[key], hide_index=True)
    date = str(final["date"].iloc[0]).strip() if "date" in final and len(final) else "session"
    st.download_button("Download all results (Excel)", to_excel({"Results": final, "Ne_fits": ss.get("ne_fits", pd.DataFrame())}),
                       file_name=f"Raman_session_{re.sub(r'[^A-Za-z0-9]+', '_', date)}_fitted.xlsx", type="primary")
    with st.expander("All columns"):
        st.dataframe(final, hide_index=True)


def corrected_splitting(combo, pkl, pref, err):
    """Ne-corrected splitting and its uncertainty, as calculated inside DiadFit's densimeter functions."""
    out = combo.copy()
    if pkl is not None:
        ne, _, _ = call(pf.calculate_Ne_corr_std_err_values, pickle_str=pkl, new_x=out["sec since midnight"], CI=0.67)
        (split_err, pk_err), _, _ = call(pf.propagate_error_split_neon_peakfit, Ne_corr=ne, df_fits=out)
        factor = ne["preferred_values"].to_numpy()
        out["Corrected_Splitting_σ_Ne"] = ((ne["upper_values"] - ne["lower_values"]).to_numpy() * out["Splitting"]) / 2
    else:
        (split_err, pk_err), _, _ = call(pf.propagate_error_split_neon_peakfit, df_fits=out, Ne_err=err, pref_Ne=pref)
        factor = pref
        out["Corrected_Splitting_σ_Ne"] = err * out["Splitting"]
    out.insert(1, "Corrected_Splitting", out["Splitting"] * factor)
    out.insert(2, "Corrected_Splitting_σ", np.asarray(split_err))
    out["Corrected_Splitting_σ_peak_fit"] = np.asarray(pk_err)
    out["Ne_Corr_applied"] = factor
    return out



# %% ----------------------------------------------------------------
# Quick peak fitting (Quick_Peak_fitting notebook): fit everything with one set of settings and an average Ne
# correction factor for the instrument, to get approximate densities while still on the Raman.

QUICK = "Quick peak fitting"
QUICK_STEPS = ("Data", QUICK)
QUICK_EXCLUDE = "Ne, NE, Si, nodiad, Spectrum, CRR, no_diad, settings"


def page_quick():
    need("files", msg="Load your data first (**Data** in the sidebar). Metadata files are not needed here.")
    s = settings()
    st.header("Quick peak fitting")
    st.markdown("Approximate densities while you are still on the Raman, e.g. to see what densities a new sample has "
                "and adjust the laser power. No Ne line files are needed: the splitting is corrected with an average "
                "Ne correction factor for your instrument, and all spectra are fitted with one set of settings. "
                f"For final numbers, use the full workflow (**Mode** in the sidebar).")

    # 1. Find the diads
    st.subheader("A · Find the diads")
    left, right = st.columns([1, 1.6], gap="large")
    with left:
        c1, c2 = st.columns(2)
        inc = c1.text_input("File names contain", "", key="q_inc", help="Leave empty for all spectra.")
        exc = c2.text_input("But not", QUICK_EXCLUDE, key="q_exc")
        files = select_names(ss.files, inc, exc)
        st.caption(f"{len(files)} diad spectra selected.")
        if not files:
            st.stop()
        with st.expander("Peak identification", expanded=True):
            c1, c2, c3 = st.columns(3)
            id_kw = dict(prominence=c1.number_input("Prominence", value=12.0, key="q_prom"),
                         width=c2.number_input("Width", value=1.0, key="q_width"),
                         height=c3.number_input("Height", value=1.0, key="q_height"))
            ex = parse_ranges(st.text_input("Exclude ranges (cm⁻¹)", "", key="q_ex",
                                            help="Ignored when finding peaks, e.g. 1308-1309 for a known spike."))
            id_cfg = pf.diad_id_config(exclude_range1=ex[0] if ex else None,
                                       exclude_range2=ex[1] if len(ex) > 1 else None, **id_kw)
    with right:
        test_file = st.selectbox("Check one spectrum", files, key="q_test")
        try:
            _, figs, _ = call(pf.identify_diad_peaks, config=id_cfg, path=spectra_path(), filename=test_file,
                              filetype=s["filetype"], plot_figure=True)
            half, _ = st.columns([1.4, 1])
            with half:
                show_figs(figs)
        except Exception as e:
            st.error(f"Could not read {test_file}: {type(e).__name__}: {e}")
            st.stop()

    if st.button(f"Find the diads in all {len(files)} spectra", type="primary", key="q_find"):
        with st.spinner(f"Finding peaks in {len(files)} spectra..."):
            try:
                (fp, _), _, _ = call(pf.loop_approx_diad_fits, spectra_path=spectra_path(), config=id_cfg,
                                     Diad_Files=files, filetype=s["filetype"], plot_figure=False)
            except Exception as e:
                st.error(f"Peak finding failed: {type(e).__name__}: {e}")
                st.stop()
        ss.q_fp = fp.reset_index(drop=True)
        for k in ("q_fits", "q_final"):
            ss.pop(k, None)
    if "q_fp" not in ss:
        st.stop()
    fp = ss.q_fp
    if set(fp["filename"]) != set(files):
        st.warning("The spectra selected have changed since the diads were found. Click the button above again.")
    with st.expander(f"Approximate peak positions ({len(fp)} spectra)"):
        cols = [c for c in ("filename", "approx_split", "Diad1_pos", "Diad2_pos", "Diad1_abs_prom",
                            "Diad2_abs_prom", "HB1_abs_prom", "HB2_abs_prom", "C13_abs_prom") if c in fp]
        st.dataframe(fp[cols], hide_index=True)
    keep = st.checkbox("Leave out spectra where no diads were found", value=True, key="q_keepok",
                       help="Spectra with no diad 1 or diad 2 position can't be fitted.")
    grp = fp[fp["Diad1_pos"].notna() & fp["Diad2_pos"].notna()].reset_index(drop=True) if keep else fp
    if len(grp) < len(fp):
        st.caption(f"Left out (no diads found): {', '.join(fp.loc[~fp['filename'].isin(grp['filename']), 'filename'])}")
    if not len(grp):
        st.info("No diads were found. Adjust the peak identification settings.")
        st.stop()

    # 2. Fit (the same panel as step 3 of the full workflow, for one set of spectra)
    st.divider()
    ss.setdefault("q_fits", {})
    old = ss.q_fits.get("Quick")
    if old is not None and len(old) and "source_file" in old and not set(old["source_file"]) <= set(grp["filename"]):
        del ss.q_fits["Quick"]  # the spectra changed since they were fitted
        ss.pop("q_final", None)
    st.subheader("B · Fit the diads")
    st.caption("One set of settings for every spectrum (the Quick_Peak_fitting notebook's). Check the example fit, "
               "fit them all, then step through the fits and drag the background windows of any that need it.")
    fit_group_ui("Quick", grp, ss.q_fits, "q_final", word="all")
    res = ss.q_fits.get("Quick")
    if res is None or not len(res):
        st.stop()

    # 3. Approximate densities
    st.divider()
    st.subheader("C · Approximate densities")
    c1, c2 = st.columns(2)
    with c1:
        pref = st.number_input("Average Ne correction factor for your instrument", value=0.9979, step=0.0001,
                               format="%.6f", key="q_pref",
                               help="From earlier sessions on the same instrument (e.g. the median from step 1 of "
                                    "the full workflow).")
        err = st.number_input("1σ of the Ne correction factor", value=2.465e-06, step=5e-07, format="%.3e",
                              key="q_err")
    with c2:
        dens = DENSIMETERS[st.selectbox("Convert splitting to CO₂ density with", list(DENSIMETERS), index=1,
                                        key="q_dens",
                                        help="Densimeters are specific to an instrument; only use the one for yours.")]
    combo = res.drop(columns=["source_file"], errors="ignore").copy()
    combo["sec since midnight"] = 30000  # no metadata in quick mode; only used for a time-varying Ne correction
    try:
        kw = dict(df_combo=combo, Ne_pickle_str=None, pref_Ne=pref, Ne_err=err, CI_split=0.67, CI_neon=0.67)
        if dens is None:
            final = corrected_splitting(combo, None, pref, err)
        elif dens[0] == "ucb":
            final, _, _ = call(pf.calculate_density_ucb, Ne_line_combo=dens[1], temp="SupCrit", **kw)
        else:
            final, _, _ = call(pf.calculate_density_cornell, lab=dens[1], temp="SupCrit", **kw)
    except Exception as e:
        st.error(f"Could not calculate densities: {type(e).__name__}: {e}")
        st.stop()
    final = final.drop(columns=["sec since midnight"], errors="ignore").reset_index(drop=True)
    ss.q_final = final
    quick_results(final)


def quick_results(final):
    has_d = "Density g/cm3" in final
    y, ye = ("Density g/cm3", "σ Density g/cm3") if has_d else ("Corrected_Splitting", "Corrected_Splitting_σ")
    m1, m2, m3 = st.columns(3)
    m1.metric("Spectra", len(final))
    m2.metric(f"Median {'density (g/cm³)' if has_d else 'corrected splitting (cm⁻¹)'}", f"{final[y].median():.3f}")
    if has_d:
        m3.metric("Highest density (g/cm³)", f"{final[y].max():.3f}")
    pts = final[["filename", "Corrected_Splitting", "Corrected_Splitting_σ", y, ye]].copy()
    pts = pts.loc[:, ~pts.columns.duplicated()]
    if has_d:
        neg = int((pts[y] <= 0).sum())
        pts = pts[pts[y] > 0]
        if neg:
            st.caption(f"{neg} spectra with a density of zero or below are not plotted (they are in the table).")
    pts = pts.assign(x_lo=pts["Corrected_Splitting"] - pts["Corrected_Splitting_σ"],
                     x_hi=pts["Corrected_Splitting"] + pts["Corrected_Splitting_σ"],
                     y_lo=pts[y] - pts[ye], y_hi=pts[y] + pts[ye])
    base = alt.Chart(pts)
    xs, ys = alt.Scale(zero=False), alt.Scale(zero=False)
    title_y = "Density (g/cm³)" if has_d else "Corrected splitting (cm⁻¹)"
    if has_d:
        layers = [base.mark_rule(color="grey").encode(x=alt.X("Corrected_Splitting:Q", scale=xs),
                                                      y=alt.Y("y_lo:Q", scale=ys), y2="y_hi:Q"),
                  base.mark_rule(color="grey").encode(x=alt.X("x_lo:Q", scale=xs), x2="x_hi:Q",
                                                      y=alt.Y(f"{y}:Q", scale=ys))]
        x_enc = alt.X("Corrected_Splitting:Q", title="Corrected splitting (cm⁻¹)", scale=xs)
    else:
        layers = []
        x_enc = alt.X("n:Q", title="Spectrum")
        pts["n"] = range(1, len(pts) + 1)
        base = alt.Chart(pts)
    dots = base.mark_point(filled=True, size=70, color="#d62728", stroke="black", strokeWidth=0.6).encode(
        x=x_enc, y=alt.Y(f"{y}:Q", title=title_y, scale=ys),
        tooltip=["filename", alt.Tooltip(f"{y}:Q", format=".4f"), alt.Tooltip(f"{ye}:Q", format=".4f"),
                 alt.Tooltip("Corrected_Splitting:Q", format=".3f")])
    show_names = st.checkbox("Label points with file names", value=False, key="q_labels")
    if show_names:
        layers.append(base.mark_text(align="left", dx=7, fontSize=9).encode(
            x=x_enc, y=alt.Y(f"{y}:Q", scale=ys), text="filename"))
    st.altair_chart(alt.layer(*layers, dots).properties(height=380).interactive(), width="stretch")

    if has_d and {"σ Density g/cm3 (from Ne+peakfit)", "σ Density g/cm3 (from densimeter)"} <= set(final.columns):
        with st.expander("Where the density uncertainty comes from"):
            e = final[final[y] > 0]
            long = pd.concat([
                pd.DataFrame({"Density": e[y], "filename": e["filename"], "Source": lbl,
                              "% error": 100 * e[col] / e[y]})
                for lbl, col in (("Ne + peak fit", "σ Density g/cm3 (from Ne+peakfit)"),
                                 ("Densimeter", "σ Density g/cm3 (from densimeter)"),
                                 ("Overall", "σ Density g/cm3"))])
            st.altair_chart(alt.Chart(long).mark_point(filled=True, size=50).encode(
                x=alt.X("Density:Q", title="Density (g/cm³)", scale=alt.Scale(zero=False)),
                y=alt.Y("% error:Q", title="% error"),
                color=alt.Color("Source:N", scale=alt.Scale(range=["#17becf", "#1f77b4", "#e6b800"]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["filename", "Source", alt.Tooltip("% error:Q", format=".1f")]
            ).properties(height=260).interactive(), width="stretch")
            if "Corrected_Splitting_σ_Ne" in final and "Corrected_Splitting_σ_peak_fit" in final:
                ne_pc = 100 * final["Corrected_Splitting_σ_Ne"] / (final["Corrected_Splitting_σ_Ne"]
                                                                    + final["Corrected_Splitting_σ_peak_fit"])
                st.caption(f"The Ne correction makes up a median {ne_pc.median():.0f}% of the splitting uncertainty.")

    cols = [c for c in ("filename", "Splitting", "Split_σ", "Corrected_Splitting", "Corrected_Splitting_σ",
                        "Density g/cm3", "σ Density g/cm3", "Preferred D") if c in final]
    st.dataframe(final[cols], hide_index=True)
    st.download_button("Download quick results (Excel)", to_excel({"Quick_fits": final}),
                       file_name="Quick_peak_fits.xlsx", type="primary", key="q_dl")
    with st.expander("All columns"):
        st.dataframe(final, hide_index=True)


# %% ----------------------------------------------------------------
# EOS calculations (Examples 5a-5f): CO2 density <-> pressure <-> depth, Monte Carlo uncertainty, microthermometry,
# and mixed H2O-CO2 fluids. Opened from the button near the documentation link in the sidebar.

EOS_NAMES = {"SW96": "Span & Wagner (1996)", "SP94": "Sterner & Pitzer (1994)"}
DZ06 = "DZ06"
DZ06_NAME = "Duan & Zhang (2006), H₂O–CO₂"
CRUST_MODELS = {
    "Constant density": None,
    "Two-step": "two-step",
    "Three-step": "three-step",
    "Four-step": "four-step",
    "Ryan (1987), Lerner et al. (2021): Hawaii": "ryan_lerner",
    "Denlinger & Flinders (2022), Lerner et al. (2024)": "denlinger_lerner",
    "Mavko & Thompson (1983), DeBari & Greene (2011)": "mavko_debari",
    "Hill & Zucca (1987)": "hill_zucca",
    "Prezzi et al. (2009): Andes": "prezzi",
    "Rasmussen et al. (2022): arcs": "rasmussen",
}
EOS_EXAMPLE_LABELS = {
    "FI_basic": "Fluid inclusion densities (Example 5d)",
    "FI_TC": "Densities with their own temperatures (Example 5a)",
    "FI_temps": "Densities, temperatures, XH₂O and Fo (Example 5e)",
    "LaPalma": "La Palma, Dayton et al. (2023) (Example 5c)",
    "FI_kilauea": "Kīlauea 2018 fluid inclusions, DeVitre & Wieser (2024) (Example 5f)",
    "Homog": "A day of microthermometry (Example 5a)",
    "ExpCond": "Experimental conditions (Example 5f)",
    "MI_XH2O": "Kīlauea melt inclusions: saturation pressure and XCO₂ (Example 5f)",
}
_EOS_EXAMPLES_CSV = {
    "FI_basic": """\
Sample,Density_g_cm3
FI1,0.389845
FI2,0.923179
FI4,0.393791
FI5,0.76928
FI7,0.741868
FI9,0.277135
FI11,0.464556
FI13,0.276345
FI15,0.0707869
FI17,0.451054
FI19,0.0355395
FI21,0.802605
FI23,0.121702
FI25,0.660509
FI27,0.407325
FI29,0.209963
FI31,0.285324
FI33,0.642488
FI35,0.579733
FI37,0.597615
FI39,0.615056
FI41,0.409778
FI43,0.175582
FI45,0.907225
FI47,0.595579
FI49,0.0181723
FI51,0.45435
FI53,0.757061
FI55,0.7439
FI57,0.377738
FI59,0.330038
FI61,0.192824
FI63,0.553261
FI65,0.615621
FI67,0.762061
FI69,0.629692
FI71,0.457444
FI73,0.824426
FI75,0.696054
FI77,0.297538
""",
    "FI_temps": """\
Sample,Density_g_cm3,T_C,XH2O,Host_Fo_content
FI1,0.458055,1048.9,0.0862584,0.897797
FI2,0.492947,1015.92,0.0852116,0.83185
FI4,0.484594,1041.59,0.0854622,0.88318
FI5,0.494431,1034.94,0.0851671,0.86987
FI7,0.476416,1034.82,0.0857075,0.86964
FI9,0.449785,1030.51,0.0865064,0.861022
FI11,0.414805,1037.95,0.0875558,0.875901
FI13,0.45572,1015.74,0.0863284,0.831484
FI15,0.460684,1030.42,0.0861795,0.86084
FI17,0.441056,1006.82,0.0867683,0.813636
FI19,0.49575,1026.76,0.0851275,0.853521
FI21,0.464604,1014.54,0.0860619,0.829088
FI23,0.414578,1014.51,0.0875627,0.829012
FI25,0.453316,1000.52,0.0864005,0.801044
FI27,0.469014,1044.78,0.0859296,0.889568
FI29,0.424314,1038.11,0.0872706,0.876215
FI31,0.476537,1003.08,0.0857039,0.806161
FI33,0.485444,1036.86,0.0854367,0.873729
FI35,0.454886,1007.36,0,0.814729
FI37,0.469349,1007.03,0,0.814055
FI39,0.232569,1034.07,0,0.868137
FI41,0.203759,1025.57,0,0.851147
FI43,0.266233,1040.44,0,0.880886
FI45,0.25206,1021.69,0,0.843376
FI47,0.20733,1035.48,0,0.870961
FI49,0.227827,1011.64,0,0.82329
FI51,0.298714,1035.73,0,0.871462
FI53,0.224873,1019.44,0,0.83889
FI55,0.299502,1034.32,0,0.868649
FI57,0.228312,1030.98,0,0.861958
FI59,0.823938,1019.63,0,0.839253
FI61,0.852563,1030.27,0,0.86054
FI63,0.852066,1031.43,0,0.862855
FI65,0.830341,1039.11,0,0.878213
FI67,0.882858,1030.96,0,0.861919
FI69,0.891784,1040.11,0,0.880221
FI71,0.860716,1029.66,0,0.859317
FI73,0.144471,1000.95,0,0.801897
FI74,0.12742,1000.95,0,0.801897
FI75,0.120274,1000.95,0,0.801897
FI76,0.118043,1000.95,0,0.801897
FI77,0.100021,1000.95,0,0.801897
FI78,0.125528,1000.95,0,0.801897
FI79,0.146125,1000.95,0,0.801897
FI80,0.123014,1000.95,0,0.801897
FI81,0.180425,1000.95,0,0.801897
FI82,0.189983,1000.95,0,0.801897
FI83,0.16889,1000.95,0,0.801897
FI84,0.144972,1000.95,0,0.801897
FI85,0.133978,1000.95,0,0.801897
FI86,0.126631,1000.95,0,0.801897
FI87,0.139484,1000.95,0,0.801897
FI88,0.123494,1000.95,0,0.801897
FI89,0.127824,1000.95,0,0.801897
FI90,0.109522,1000.95,0,0.801897
FI91,0.0641347,1000.95,0,0.801897
FI92,0.0551061,1000.95,0,0.801897
FI93,0.0701951,1000.95,0,0.801897
FI94,0.120983,1000.95,0,0.801897
FI95,0.02,1000.95,0,0.801897
""",
    "FI_TC": """\
Sample,Density_g_cm3,Temp in C
FI1,0.1,1100
FI2,0.4,1200
FI3,0.7,1150
FI4,1.1,1200
FI5,1.5,1300
""",
    "FI_kilauea": """\
Density_g_cm3
0.176605
0.180578
0.180858
0.147317
0.102414
0.0803778
0.204097
0.127332
0.125537
0.16775
0.159701
0.176282
0.167494
0.176797
0.17633
0.178826
0.176438
0.175105
0.160511
0.176875
0.157899
0.101636
0.101804
0.113647
0.113666
0.114718
0.0989431
0.0742651
0.0447831
0.0436817
0.0875125
0.0805707
0.297532
0.137238
0.0904184
0.0704659
0.0750395
0.0750335
0.0789261
0.0571477
0.0711846
0.0727867
0.0723865
0.0844741
0.0634519
0.0660197
0.0627109
0.227915
0.0968173
0.114885
0.0935808
0.0939651
0.0746365
0.127256
0.151983
0.12942
0.188562
0.152333
0.116219
0.130045
0.142797
0.268149
0.212907
0.102784
0.101355
0.0994334
0.067634
0.0909767
0.0871293
0.0986765
0.215183
0.130083
0.0640455
0.133797
0.0533538
0.0535889
0.133794
0.0638603
0.185686
0.0887918
0.073196
0.0805408
0.116295
0.1271
0.0657622
0.0559182
0.0628467
0.219377
0.126707
0.0786768
0.0903319
0.126214
0.0770637
0.060058
0.0428755
0.0796187
0.143702
0.130823
0.0860573
0.118696
0.102053
0.0835367
0.0849264
0.0934872
0.0806257
0.130631
0.117929
0.116702
0.198979
0.122376
0.12637
0.120522
0.130238
0.135465
0.125361
0.114318
0.116408
0.117806
0.109444
0.134293
0.121505
0.0632489
0.0827469
""",
    "LaPalma": """\
SAMPLE,FileName,Density (g/cm^3),Fo
0,03 LM0 G1 FI1,0.875343,0.807341
0,06 LM0 G2 FI1,0.78043,0.838388
0,17 LM0 G3 FI3,0.936785,0.848989
0,11 LM0 G3 FI1 (CRR),0.928828,0.848989
0,19 LM0 G3 FI4,0.928514,0.848989
0,24 LM0 G3 FI5,0.92845,0.848989
0,13 LM0 G3 FI2,0.923662,0.848989
0,28 LM0 G3 FI7,0.928584,0.851612
0,30 LM0 G3 FI8,0.916107,0.851612
0,26 LM0 G3 FI6,0.915071,0.851612
0,34 LM0 G3 FI10,0.940057,0.847959
0,36 LM0 G3 FI11,0.938317,0.847959
0,32 LM0 G3 FI9,0.929378,0.847959
0,41 LM0 G5 FI2,0.904796,0.857835
0,39 LM0 G5 FI1,0.87954,0.857835
0,43 LM0 G5 FI3,0.845183,0.857835
0,54 LM0 G5 FI8 (CRR),0.91148,0.853526
0,47 LM0 G5 FI5,0.925117,0.855035
0,49 LM0 G5 FI6,0.921685,0.855035
0,56 LM0 G5 FI9,0.917109,0.855035
0,64 LM0 G6 FI2 (CRR),0.771258,0.818523
0,60 LM0 G6 FI1,0.769158,0.818523
0,73 LM0 G7 FI4,0.815905,0.82166
0,75 LM0 G7 FI5,0.781358,0.82166
0,69 LM0 G7 FI2,0.858711,0.821262
0,71 LM0 G7 FI3,0.850895,0.821262
0,79 LM0 G7 FI7,0.779352,0.821262
0,67 LM0 G7 FI1,0.738395,0.821262
0,85 LM0 G8 FI3,0.959811,0.857182
0,02 LM0_G8_FI4,0.90472,0.849416
0,04 LM0_G9_FI1,0.809634,0.806225
2,01 LM-2 G1 FI1,0.875803,0.807932
2,84 LM-2 G10 FI4,0.821356,0.814217
2,78 LM-2 G10 FI1,0.821194,0.8044
2,82 LM-2 G10 FI3,0.813774,0.8044
2,80 LM-2 G10 FI2,0.802568,0.803441
2,18 LM-2 G3 FI5,0.941523,0.855186
2,13 LM-2 G3 FI3,0.927334,0.855186
2,17 LM-2 G3 FI4 (CRR),0.893954,0.855186
2,12 LM-2 G3 FI2 (CRR),0.941838,0.8565
2,08 LM-2 G3 FI1 (CRR),0.916818,0.8565
2,27 LM-2 G4 FI4,0.889767,0.840851
2,25 LM-2 G4 FI3,0.879852,0.840851
2,30 LM-2 G6 FI1,0.835748,0.805124
2,32 LM-2 G6 FI2,0.824109,0.805124
2,34 LM-2 G6 FI3,0.873575,0.805209
2,42 LM-2 G7 FI5,0.912041,0.842961
2,48 LM-2 G7 FI8,0.900444,0.842961
2,44 LM-2 G7 FI6,0.893345,0.842961
2,38 LM-2 G7 FI2,0.948373,0.846418
2,46 LM-2 G7 FI7,0.942425,0.846418
2,36 LM-2 G7 FI1,0.942062,0.846418
2,40 LM-2 G7 FI3,0.938681,0.846418
2,52 LM-2 G8 FI2,0.885568,0.817978
2,56 LM-2 G8 FI4,0.883182,0.817978
2,54 LM-2 G8 FI3,0.860377,0.817978
2,50 LM-2 G8 FI1,0.858931,0.817978
2,58 LM-2 G8 FI5,0.855869,0.817978
2,76 LM-2 G9 FI9,0.981088,0.855674
2,74 LM-2 G9 FI8,0.957259,0.855674
2,70 LM-2 G9 FI7,0.941395,0.855674
2,62 LM-2 G9 FI2,0.939937,0.855674
2,60 LM-2 G9 FI1,0.931827,0.855674
2,68 LM-2 G9 FI5,0.920052,0.858702
4,33 LM4 G10 FI1,0.883142,0.817535
4,35 LM4 G10 FI2,0.88019,0.817535
4,37 LM4 G11 FI1,0.802879,0.807883
4,41 LM4 G11 FI3,0.796047,0.807883
4,39 LM4 G11 FI2,0.790258,0.807883
4,45 LM4 G11 FI5,0.838458,0.807025
4,43 LM4 G11 FI4,0.821713,0.807025
4,49 LM4 G12 FI2,0.82784,0.814658
4,47 LM4 G12 FI1,0.826703,0.814658
4,57  LM4 G15 FI2,0.895228,0.814951
4,09 LM4 G15 FI8,0.891012,0.814951
4,07 LM4 G15 FI7,0.886514,0.814951
4,05 LM4 G15 FI6,0.87694,0.814951
4,59 LM4 G15 FI3,0.84823,0.814951
4,55 LM4 G15 FI1,0.833456,0.814951
4,03 LM4 G15 FI4,0.853889,0.79595
4,01 LM4 G15 FI5,0.834792,0.79595
4,13 LM4 G16 FI2,0.884012,0.799693
4,11 LM4 G16 FI1,0.871429,0.799693
4,11 LM4 G3 FI1,0.871827,0.802685
4,13 LM4 G3 FI2,0.896365,0.79995
4,18 LM4 G5 FI1,0.81952,0.803139
4,22 LM4 G7 FI1,0.901146,0.823838
4,25 LM4 G8 FI1,0.933373,0.802868
4,27 LM4 G8 FI2,0.823968,0.801127
4,29 LM4 G8 FI3,0.801258,0.801127
6,01 LM6 G1 FI1,0.83343,0.804681
6,07 LM6 G1 FI4,0.831903,0.804335
6,03 LM6 G1 FI2,0.879573,0.801251
6,05 LM6 G1 FI3,0.796166,0.801251
6,72 LM6 G10 FI1,0.848642,0.818041
6,09 LM6 G2 FI1,0.807919,0.81445
6,11 LM6 G3 FI1,0.845095,0.800394
6,11 LM6 G4 FI6,0.85319,0.806418
6,03 LM6 G4 FI2,0.847239,0.807622
6,05 LM6 G4 FI3,0.847081,0.807622
6,50 LM6 G8 FI18,0.907188,0.823786
6,46 LM6 G8 FI15,0.903078,0.823786
6,34 LM6 G8 FI9,0.898324,0.823786
6,48 LM6 G8 FI16,0.89779,0.823786
6,42 LM6 G8 FI13,0.896873,0.823786
6,36 LM6 G8 FI10,0.892459,0.823786
6,38 LM6 G8 FI11,0.892183,0.823786
6,52 LM6 G8 FI20,0.857856,0.823786
6,28 LM6 G8 FI2,0.908746,0.825611
6,30 LM6 G8 FI4,0.908053,0.825611
6,32 LM6 G8 FI5,0.905506,0.825611
6,26 LM6 G8 FI1,0.877847,0.825611
6,62 LM6 G8 FI30,0.89718,0.832297
6,60 LM6 G8 FI31,0.894961,0.832297
6,54 LM6 G8 FI21,0.897539,0.826493
""",
    "Homog": """\
T_c_Homog,Sample,homog_to
30,FI1,L
25,FI2,L
20,FI3,L
15,FI4,V
10,FI5,L
5,FI6,L
0,FI7,L
-5,FI8,L
-10,FI9,L
-15,FI10,L
-20,FI11,L
-25,FI12,L
-30,FI13,L
-35,FI14,V
""",
    "ExpCond": """\
Experiment,P_kbar,XH2O,T_K
test1,1,0.1,1200
test2,2,0.2,1400
test3,4,0,800
test4,1,0,1500
test5,0.5,1,1200
test6,0.2,1,1200
test7,3,0.3,1200
test8,5,0.5,1200
test9,10,0.1,1200
test10,12,0,1200
test11,5,0,1200
test12,2,0,1200
test13,3,0,1200
test14,4,0,1200
test15,5,0,1200
""",
    "MI_XH2O": """\
Sat P (Bars),XCO2 (molar)
310,0.959107
360,0.963423
430,0.968782
970,0.986911
600,0.978391
590,0.977872
610,0.977936
1040,0.987259
1010,0.98683
50,0.776521
700,0.980463
530,0.975491
900,0.984789
390,0.969426
790,0.981624
350,0.961671
420,0.970506
670,0.976191
430,0.970789
830,0.985864
640,0.979014
590,0.977061
740,0.981996
650,0.981395
680,0.980341
760,0.983105
970,0.986328
380,0.963021
790,0.982659
560,0.965618
830,0.974682
1470,0.984738
720,0.969914
680,0.971606
910,0.976437
700,0.970586
870,0.974362
800,0.975573
910,0.978374
300,0.943107
670,0.973002
330,0.961848
470,0.972481
640,0.981376
750,0.981975
340,0.967224
650,0.979691
500,0.975628
250,0.958947
280,0.958227
460,0.973346
960,0.983155
2110,0.990094
210,0.922521
780,0.987888
780,0.9839
350,0.940452
390,0.953202
380,0.954025
390,0.953041
410,0.954533
130,0.890319
180,0.908913
190,0.914514
340,0.949632
180,0.922047
20,0.494103
280,0.964107
480,0.995854
360,0.994854
190,0.948876
630,0.963479
380,0.94854
440,0.955687
450,0.95617
440,0.953286
40,0.74257
50,0.774532
40,0.735565
30,0.647492
150,0.935276
40,0.705971
50,0.772124
80,0.843587
330,0.941494
310,0.931451
300,0.941799
400,0.948973
520,0.960155
50,0.826438
140,0.913384
180,0.938955
240,0.948876
280,0.956041
390,0.962514
340,0.966291
50,0.78982
20,0.434565
40,0.747296
70,0.844913
420,0.958336
40,0.764205
60,0.846291
""",
}


def eos_example(name):
    return pd.read_csv(io.StringIO(_EOS_EXAMPLES_CSV[name]))


@st.cache_data(show_spinner=False)
def _has_coolprop():
    try:
        import CoolProp  # noqa: F401  (needed by DiadFit for the Span & Wagner EOS)
        return True
    except Exception:
        return False


def _guess(cols, words):
    low = {c: str(c).lower() for c in cols}
    for w in words:
        for c in cols:
            if w in low[c]:
                return c
    return None


def eos_data(key, default, examples, help=None):
    """Editable table of inputs: type or paste values, upload a spreadsheet, or load an example.
    Returns (table, sig); sig changes when the source changes (used in widget keys that depend on the columns)."""
    src = st.radio("Input", ["Type or paste", "Upload a spreadsheet", "Example"], horizontal=True,
                   key=key + "_src", help=help)
    df, sig = default, "typed"
    if src == "Upload a spreadsheet":
        up = st.file_uploader("Spreadsheet (.xlsx or .csv)", type=["xlsx", "xls", "csv"], key=key + "_up")
        if up is None:
            st.caption("Or switch to **Example** to try one of the DiadFit examples.")
            return None, None
        try:
            if up.name.lower().endswith(".csv"):
                df = pd.read_csv(up)
                sig = up.name
            else:
                sheets = pd.ExcelFile(up).sheet_names
                sheet = st.selectbox("Sheet", sheets, key=key + "_sheet") if len(sheets) > 1 else sheets[0]
                df = pd.read_excel(up, sheet_name=sheet)
                sig = f"{up.name}:{sheet}"
        except Exception as e:
            st.error(f"Could not read {up.name}: {type(e).__name__}: {e}")
            return None, None
    elif src == "Example":
        name = st.selectbox("Example", examples, format_func=EOS_EXAMPLE_LABELS.get, key=key + "_ex")
        df, sig = eos_example(name), name
    sig = re.sub(r"\W+", "_", str(sig))[:40]
    with st.expander(f"Data ({len(df)} rows): edit cells, paste from Excel or add rows", expanded=len(df) <= 6):
        df = st.data_editor(df, num_rows="dynamic", hide_index=True, width="stretch", key=f"{key}_ed_{sig}")
    return df.reset_index(drop=True), sig


def col_pick(df, label, words, key, optional=False, numeric=True, help=None):
    cols = [c for c in df.columns if not numeric or pd.to_numeric(df[c], errors="coerce").notna().any()]
    opts = ([None] if optional else []) + cols
    if not opts:
        st.error(f"No column for {label.lower()}.")
        st.stop()
    g = _guess(cols, words)
    idx = opts.index(g) if g in opts else 0
    return st.selectbox(label, opts, index=idx, key=key, help=help,
                        format_func=lambda c: "(none)" if c is None else str(c))


def num_col(df, col):
    return pd.to_numeric(df[col], errors="coerce").reset_index(drop=True)


def temp_input(df, key, sig, default_C=1150.0, label="Entrapment temperature"):
    """Entrapment temperature in K for each row: one value, or a column in °C or K."""
    has_col = _guess(df.columns, ["t_c", "temp", "t_k", "tk"]) is not None
    how = st.radio(label, ["One value", "From a column"], index=1 if has_col else 0, horizontal=True,
                   key=f"{key}_how_{sig}")
    if how == "One value":
        t_c = st.number_input("Temperature (°C)", value=default_C, step=10.0, key=key + "_tc")
        return pd.Series(t_c + 273.15, index=range(len(df)), dtype=float), f"{t_c:g} °C"
    a, b = st.columns([2, 1])
    with a:
        col = col_pick(df, "Temperature column", ["t_c", "temp", "t_k", "tk"], f"{key}_col_{sig}")
    guess_k = bool(re.search(r"(^|[_\s])k($|[_\s)])|t_k|kelvin", str(col).lower()))
    unit = b.radio("Unit", ["°C", "K"], index=1 if guess_k else 0, key=f"{key}_unit_{sig}_{col}")
    t = num_col(df, col)
    return (t + 273.15 if unit == "°C" else t), f"column {col} ({unit})"


def eos_choice(key, label="Equation of state", mixed=False):
    """Pick an EOS. mixed=True also offers the H₂O–CO₂ EOS of Duan & Zhang (2006)."""
    cp = _has_coolprop()
    opts = list(EOS_NAMES) + ([DZ06] if mixed else [])
    eos = st.radio(label, opts, format_func=lambda e: EOS_NAMES.get(e, DZ06_NAME), index=0 if cp else 1,
                   horizontal=True, key=key,
                   help="Span & Wagner and Sterner & Pitzer are for pure CO₂. Duan & Zhang (2006) is for an H₂O–CO₂ "
                        "fluid: the pressure is calculated for the fluid as trapped, before any H₂O was lost."
                   if mixed else None)
    if eos in ("SW96", DZ06) and not cp:
        st.warning(f"{EOS_NAMES.get(eos, DZ06_NAME)} needs the CoolProp package (`conda install -c conda-forge "
                   "coolprop`, then restart the app). Use Sterner & Pitzer (1994) instead.")
        st.stop()
    return eos


@st.cache_data(show_spinner=False, max_entries=16)
def dz06_pressure(rho, t_k, xh2o, t_amb_k, hloss):
    """Entrapment pressure (kbar) of an H₂O–CO₂ fluid (Duan & Zhang 2006) for each inclusion. Cached: it is slow."""
    res, _, _ = call(pf.calculate_entrapment_P_XH2O, XH2O=pd.Series(xh2o, dtype=float),
                     CO2_dens_gcm3=pd.Series(rho, dtype=float), T_K=pd.Series(t_k, dtype=float),
                     T_K_ambient=t_amb_k)
    col = "P_kbar_mixCO2_DZ06_Hloss" if hloss else "P_kbar_mixCO2_DZ06_no_Hloss"
    return np.asarray(res[col], float), np.asarray(res["P_kbar_pureCO2_DZ06"], float)


def crust_input(key, mc=False):
    """Crustal density model -> (keyword arguments for DiadFit, short description)."""
    names = [n for n in CRUST_MODELS if not (mc and CRUST_MODELS[n] == "four-step")]
    name = st.selectbox("Crustal density model (pressure → depth)", names, key=key + "_model",
                        help="The published profiles return no depth outside the range they cover.")
    m = CRUST_MODELS[name]
    if m is None:
        rho = st.number_input("Crustal density (kg/m³)", value=2700.0, step=50.0, key=key + "_rho")
        return dict(crust_dens_kgm3=float(rho)), f"{rho:g} kg/m³"
    if m in ("two-step", "three-step", "four-step"):
        n = {"two-step": 2, "three-step": 3, "four-step": 4}[m]
        d_def, r_def = {2: ((14.0,), (2800.0, 3100.0)), 3: ((5.0, 14.0), (2700.0, 3000.0, 3100.0)),
                        4: ((5.0, 14.0, 20.0), (2700.0, 3000.0, 3100.0, 4000.0))}[n]
        kw = dict(model=m)
        cols = st.columns(n)
        for j in range(n):
            kw[f"rho{j + 1}"] = float(cols[j].number_input(f"ρ{j + 1} (kg/m³)", value=r_def[j], step=50.0,
                                                           key=f"{key}_r{j}_{n}"))
        cols = st.columns(n)
        for j in range(n - 1):
            kw[f"d{j + 1}"] = float(cols[j + 1].number_input(f"Step {j + 1} depth (km)", value=d_def[j], step=1.0,
                                                             key=f"{key}_d{j}_{n}",
                                                             help="Depth below the surface where the density changes."))
        st.caption("ρ1 from the surface to the first step, ρ2 below it" + (", and so on." if n > 2 else "."))
        return kw, f"{name.lower()} ({', '.join(f'{v:g}' for k_, v in kw.items() if k_ != 'model')})"
    return dict(model=m), name


def eos_chart(df, x, y, yerr=None, xerr=None, color=None, reverse_y=False, height=360, tooltip=None, xtitle=None,
              ytitle=None, label=None):
    d = df.copy()
    xs, ys = alt.Scale(zero=False), alt.Scale(zero=False, reverse=reverse_y)
    base = alt.Chart(d)
    layers = []
    if yerr is not None:
        d["_ylo"], d["_yhi"] = d[y] - d[yerr], d[y] + d[yerr]
        base = alt.Chart(d)
        layers.append(base.mark_rule(color="grey").encode(x=alt.X(f"{x}:Q", scale=xs),
                                                          y=alt.Y("_ylo:Q", scale=ys), y2="_yhi:Q"))
    if xerr is not None:
        d["_xlo"], d["_xhi"] = d[x] - d[xerr], d[x] + d[xerr]
        base = alt.Chart(d)
        layers.append(base.mark_rule(color="grey").encode(x=alt.X("_xlo:Q", scale=xs), x2="_xhi:Q",
                                                          y=alt.Y(f"{y}:Q", scale=ys)))
    enc = dict(x=alt.X(f"{x}:Q", title=xtitle or str(x), scale=xs), y=alt.Y(f"{y}:Q", title=ytitle or str(y), scale=ys),
               tooltip=tooltip or [x, y])
    if color is not None:
        enc["color"] = alt.Color(f"{color}:N", legend=alt.Legend(orient="top", title=str(color)))
        layers.append(base.mark_point(filled=True, size=60, stroke="black", strokeWidth=0.5).encode(**enc))
    else:
        layers.append(base.mark_point(filled=True, size=60, color="#d62728", stroke="black", strokeWidth=0.5)
                      .encode(**enc))
    if label is not None:
        layers.append(base.mark_text(align="left", dx=7, fontSize=9).encode(x=alt.X(f"{x}:Q", scale=xs),
                                                                         y=alt.Y(f"{y}:Q", scale=ys), text=f"{label}:N"))
    st.altair_chart(alt.layer(*layers).properties(height=height).interactive(), width="stretch")


def _safe_name(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(s)).strip("_") or "results"


EOS_PAGES = {
    "Calculating pressure and depth for FI": "eos_pressure_depth",
    "Propagating uncertainty": "eos_monte_carlo",
    "Microthermometry": "eos_microthermometry",
    "Visualizing CO₂ EOS": "eos_ptd",
    "H₂O–CO₂ fluids": "eos_h2o",
}


def page_eos(name):
    st.header(name)
    st.caption("EOS calculations with DiadFit (Examples 5a–5f). These work on their own; you don't need to load "
               "spectra.")
    globals()[EOS_PAGES[name]]()


def page_bub(name):
    st.header(name)
    st.caption("Vapour bubble calculations with DiadFit (Example 8a). These work on their own; you don't need to "
               "load spectra.")
    globals()[BUB_PAGES[name]]()


def eos_pressure_depth():
    st.markdown("Pressure from each fluid inclusion's CO₂ density and entrapment temperature (along its isochore), "
                "then depth from a crustal density model.")
    left, right = st.columns([1, 1.5], gap="large")
    with left:
        df, sig = eos_data("e1", pd.DataFrame({"Sample": ["FI1", "FI2"], "Density_g_cm3": [0.9, 0.4]}),
                           ["FI_basic", "FI_TC", "LaPalma", "FI_temps"])
        if df is None or not len(df):
            return
        a, b = st.columns(2)
        with a:
            dcol = col_pick(df, "CO₂ density column (g/cm³)", ["dens"], f"e1_d_{sig}")
        with b:
            scol = col_pick(df, "Sample name column", ["sample", "file", "name", "id"], f"e1_s_{sig}",
                            optional=True, numeric=False)
        t_k, t_desc = temp_input(df, "e1_t", sig)
        eos = eos_choice("e1_eos", mixed=True)
        xh = None
        if eos == DZ06:
            hcol = _guess(df.columns, ["xh2o"])
            how = st.radio("XH₂O (molar, in the fluid when trapped)", ["One value", "From a column"],
                           index=1 if hcol else 0, horizontal=True, key=f"e1_xh_how_{sig}")
            if how == "One value":
                xh = pd.Series(st.number_input("XH₂O", value=0.1, min_value=0.0, max_value=0.99, step=0.01,
                                               key="e1_xh"), index=range(len(df)), dtype=float)
                x_desc = f"XH₂O {xh.iloc[0]:g}"
            else:
                xc = col_pick(df, "XH₂O column", ["xh2o"], f"e1_xhc_{sig}")
                xh, x_desc = num_col(df, xc), f"XH₂O from column {xc}"
            a, b = st.columns([1.4, 1])
            hloss = a.radio("The H₂O was", ["Lost from the inclusion", "Kept (as a film)"], key="e1_hloss",
                            help="Lost: the measured CO₂ density is all that is left, so the bulk density is "
                                 "recalculated with the H₂O added back. Kept: H₂O is still in the inclusion as a "
                                 "film on the walls (Hansteen & Klügel 2008; Example 5f).") == "Lost from the inclusion"
            t_amb = b.number_input("Room temperature (°C)", value=37.0, step=1.0, key="e1_amb",
                                   help="Temperature at which the CO₂ density was measured.")
        crust, c_desc = crust_input("e1_c")
    rho = num_col(df, dcol)
    ok = rho.notna() & t_k.notna() & (xh.notna() if xh is not None else True)
    if not ok.any():
        right.info("Enter at least one density and temperature" + (" and XH₂O." if xh is not None else "."))
        return
    try:
        if eos == DZ06:
            with right, st.spinner("Calculating with the H₂O–CO₂ EOS (slow for many inclusions)..."):
                p_mix, p_pure = dz06_pressure(tuple(rho[ok]), tuple(t_k[ok]), tuple(xh[ok]), t_amb + 273.15, hloss)
            P = pd.DataFrame({"P_kbar": p_mix, "P_MPa": 100 * p_mix})
        else:
            P, _, _ = call(pf.calculate_P_for_rho_T, CO2_dens_gcm3=rho[ok].reset_index(drop=True),
                           T_K=t_k[ok].reset_index(drop=True), EOS=eos)
        D, _, _ = call(pf.convert_pressure_to_depth, P_kbar=P["P_kbar"], **crust)
    except Exception as e:
        right.error(f"Calculation failed: {type(e).__name__}: {e}")
        return
    src = df[ok.to_numpy()].reset_index(drop=True)
    out = pd.DataFrame({"Sample": src[scol].astype(str) if scol is not None else [f"{i + 1}" for i in range(len(src))],
                        "CO2_dens_gcm3": rho[ok].to_numpy(), "T_C": t_k[ok].to_numpy() - 273.15,
                        "P_kbar": np.asarray(P["P_kbar"], float), "P_MPa": np.asarray(P["P_MPa"], float),
                        "Depth_km": np.asarray(D, float)})
    if eos == DZ06:
        out.insert(3, "XH2O", xh[ok].to_numpy())
        out["P_kbar_pure_CO2_DZ06"] = p_pure
        out["P_mixed/P_pure"] = out["P_kbar"] / out["P_kbar_pure_CO2_DZ06"]
    extra = [c for c in src.columns if c not in (dcol, scol)]
    out = pd.concat([out, src[extra].add_prefix("in: ")], axis=1)
    with right:
        st.subheader("Results")
        if len(out) == 1:
            m1, m2, m3 = st.columns(3)
            m1.metric("Pressure", f"{out['P_kbar'].iloc[0]:.3f} kbar")
            m2.metric("Pressure", f"{out['P_MPa'].iloc[0]:.1f} MPa")
            m3.metric("Depth", f"{out['Depth_km'].iloc[0]:.2f} km" if np.isfinite(out['Depth_km'].iloc[0]) else "–")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Inclusions", len(out))
            m2.metric("Median pressure", f"{out['P_kbar'].median():.2f} kbar")
            m3.metric("Median depth", f"{out['Depth_km'].median():.1f} km")
            num = [c for c in out.columns if c not in ("Sample",) and pd.to_numeric(out[c], errors="coerce").notna().any()]
            a, b, c = st.columns(3)
            xc = a.selectbox("x axis", num, index=0, key="e1_x")
            yc = b.selectbox("y axis", ["Depth_km", "P_kbar", "P_MPa"], key="e1_y")
            cc = c.selectbox("Colour by", [None] + [x for x in out.columns if x.startswith("in: ")], key="e1_col",
                             format_func=lambda v: "(none)" if v is None else v)
            plot = out.assign(**{xc: pd.to_numeric(out[xc], errors="coerce")})
            eos_chart(plot, xc, yc, color=cc, reverse_y=True,
                      tooltip=["Sample", alt.Tooltip("CO2_dens_gcm3:Q", format=".4f"),
                               alt.Tooltip("P_kbar:Q", format=".3f"), alt.Tooltip("Depth_km:Q", format=".2f")])
        if out["Depth_km"].isna().any():
            st.caption(f"{int(out['Depth_km'].isna().sum())} pressures are outside the range of the crustal "
                       "density model, so they have no depth.")
        eos_desc = (f"{DZ06_NAME}, {x_desc}, H₂O {'lost' if hloss else 'kept'}" if eos == DZ06 else EOS_NAMES[eos])
        st.caption(f"{eos_desc}; temperature: {t_desc}; crust: {c_desc}.")
        if eos == DZ06:
            r_ = out["P_mixed/P_pure"]
            st.caption(f"Pressures are {100 * (r_.min() - 1):.0f}–{100 * (r_.max() - 1):.0f}% higher than for "
                       "pure CO₂ with the same EOS (column P_kbar_pure_CO2_DZ06).")
        st.dataframe(out, hide_index=True)
        st.download_button("Download (Excel)", to_excel({"Pressure_depth": out}), file_name="FI_pressure_depth.xlsx",
                           key="e1_dl")
        if len(out) > 1 and st.checkbox("Compare crustal density models (Example 5d)", key="e1_cmp"):
            rows = []
            for name, m in CRUST_MODELS.items():
                kw = dict(crust_dens_kgm3=crust.get("crust_dens_kgm3", 2700.0)) if m is None else (
                    crust if crust.get("model") == m else
                    {"two-step": dict(model=m, d1=14.0, rho1=2800.0, rho2=3100.0),
                     "three-step": dict(model=m, d1=5.0, d2=14.0, rho1=2700.0, rho2=3000.0, rho3=3100.0),
                     "four-step": dict(model=m, d1=5.0, d2=14.0, d3=20.0, rho1=2700.0, rho2=3000.0, rho3=3100.0,
                                       rho4=4000.0)}.get(m, dict(model=m)))
                try:
                    dd, _, _ = call(pf.convert_pressure_to_depth, P_kbar=P["P_kbar"], **kw)
                    rows.append(pd.DataFrame({"CO2_dens_gcm3": out["CO2_dens_gcm3"], "Depth_km": np.asarray(dd, float),
                                              "Sample": out["Sample"], "Model": name}))
                except Exception:
                    pass
            cmp_df = pd.concat(rows) if rows else pd.DataFrame()
            if len(cmp_df):
                st.altair_chart(alt.Chart(cmp_df.dropna()).mark_point(filled=True, size=40).encode(
                    x=alt.X("CO2_dens_gcm3:Q", title="CO₂ density (g/cm³)"),
                    y=alt.Y("Depth_km:Q", title="Depth (km)", scale=alt.Scale(reverse=True)),
                    color=alt.Color("Model:N", legend=alt.Legend(orient="bottom", columns=2, title=None)),
                    tooltip=["Sample", "Model", alt.Tooltip("Depth_km:Q", format=".2f")]
                ).properties(height=360).interactive(), width="stretch")
                st.caption("Step models not selected above use the defaults of Example 5d; the constant density is "
                           "the one above (or 2700 kg/m³).")


def _err_input(label, key, default, unit, pct_ok=True, dist_default="normal", type_default="Abs"):
    """± uncertainty: (value, 'Abs' or 'Perc', 'normal' or 'uniform')."""
    a, b, c = st.columns([1.2, 1, 1])
    v = a.number_input(f"± {label}", value=float(default), min_value=0.0, key=key + "_v", format="%.4g")
    t = b.selectbox("As", ["Abs", "Perc"], format_func={"Abs": unit, "Perc": "%"}.get, key=key + "_t",
                    disabled=not pct_ok, index=1 if type_default == "Perc" else 0)
    d = c.selectbox("Distribution", ["normal", "uniform"], index=0 if dist_default == "normal" else 1, key=key + "_d")
    return v, t, d


def eos_monte_carlo():
    st.markdown("Propagate uncertainty in entrapment temperature, CO₂ density, crustal density and XH₂O into "
                "pressure and depth by Monte Carlo simulation (Examples 5c and 5e). Each inclusion is simulated "
                "N times; the spread gives its 1σ.")
    left, right = st.columns([1, 1.5], gap="large")
    with left:
        df, sig = eos_data("e2", pd.DataFrame({"Sample": ["FI1", "FI2"], "Density_g_cm3": [0.9, 0.4]}),
                           ["LaPalma", "FI_temps", "FI_basic"])
        if df is None or not len(df):
            return
        a, b = st.columns(2)
        with a:
            dcol = col_pick(df, "CO₂ density column (g/cm³)", ["dens"], f"e2_d_{sig}")
        with b:
            scol = col_pick(df, "Sample name column", ["file", "sample", "name", "id"], f"e2_s_{sig}",
                            optional=True, numeric=False)
        t_k, t_desc = temp_input(df, "e2_t", sig)
        st.markdown("**Uncertainties (1σ)**")
        eT = _err_input("temperature", "e2_eT", 50, "K")
        eD = _err_input("CO₂ density", "e2_eD", 0.002925, "g/cm³")
        eos = eos_choice("e2_eos")
        crust, c_desc = crust_input("e2_c", mc=True)
        eC = (0.0, "Abs", "normal")
        if "crust_dens_kgm3" in crust:
            eC = _err_input("crustal density", "e2_eC", 0, "kg/m³")
        use_h2o = st.checkbox("Include H₂O in the fluid (Duan & Zhang 2006; much slower)", key="e2_h2o",
                              help="Uses the mixed H₂O–CO₂ EOS for every simulation, assuming H was lost.")
        xh = None
        if use_h2o:
            hcol = _guess(df.columns, ["xh2o"])
            how = st.radio("XH₂O", ["One value", "From a column"], index=1 if hcol else 0, horizontal=True,
                           key=f"e2_xh_how_{sig}")
            if how == "One value":
                xh = st.number_input("XH₂O (molar)", value=0.1, min_value=0.0, max_value=1.0, step=0.01, key="e2_xh")
            else:
                xh = num_col(df, col_pick(df, "XH₂O column", ["xh2o"], f"e2_xhc_{sig}"))
            eX = _err_input("XH₂O", "e2_eX", 0.05, "abs.")
        a, b = st.columns(2)
        n_dup = int(a.number_input("Simulations per inclusion", value=1000, min_value=50, max_value=20000, step=100,
                                   key="e2_n"))
        rho = num_col(df, dcol)
        ok = (rho.notna() & t_k.notna()).to_numpy()
        names = (df[scol].astype(str) if scol is not None else pd.Series([f"FI {i + 1}" for i in range(len(df))]))[ok]
        names = names.reset_index(drop=True)
        fig_i = b.selectbox("Show the simulation for", range(len(names)), format_func=lambda i: names.iloc[i],
                            key=f"e2_fig_{sig}") if len(names) else 0
        n_calc = int(ok.sum()) * n_dup
        if use_h2o and n_calc > 20000:
            st.warning(f"That is {n_calc:,} mixed-fluid calculations, which can take many minutes. Try fewer "
                       "simulations first.")
        go = st.button(f"Run {n_calc:,} simulations", type="primary", key="e2_go", disabled=not ok.any())
    if go:
        kw = dict(sample_ID=names, CO2_dens_gcm3=rho[ok].reset_index(drop=True),
                  T_K=t_k[ok].reset_index(drop=True), multiprocess=False, EOS=eos, N_dup=n_dup,
                  plot_figure=False, fig_i=0,
                  error_T_K=eT[0], error_type_T_K=eT[1], error_dist_T_K=eT[2],
                  error_CO2_dens=eD[0], error_type_CO2_dens=eD[1], error_dist_CO2_dens=eD[2],
                  error_crust_dens=eC[0], error_type_crust_dens=eC[1], error_dist_crust_dens=eC[2], **crust)
        if use_h2o:
            kw.update(XH2O=(xh[ok].reset_index(drop=True) if isinstance(xh, pd.Series) else xh),
                      error_XH2O=eX[0], error_type_XH2O=eX[1], error_dist_XH2O=eX[2])
        with right, st.spinner(f"Running {n_calc:,} simulations..."):
            try:
                (av, allr, _), _, _ = call(pf.propagate_FI_uncertainty, **kw)
            except Exception as e:
                st.error(f"Simulation failed: {type(e).__name__}: {e}")
                return
            # The figure, for the chosen inclusion only: DiadFit's figure code fails for any inclusion but the first
            # (it looks up row 0 by label), so it is made from a separate run of that one inclusion.
            one = {k_: (v_.iloc[[int(fig_i)]].reset_index(drop=True) if isinstance(v_, pd.Series) else v_)
                   for k_, v_ in kw.items()}
            one.update(plot_figure=True, fig_i=0)
            ss.e2_fig_name = names.iloc[int(fig_i)]
            try:
                _, figs, _ = call(pf.propagate_FI_uncertainty, _dpi=90, **one)
            except Exception:
                figs = []
        src = df[ok].reset_index(drop=True)
        ss.e2_res = (av.reset_index(drop=True), allr, figs, src, f"{EOS_NAMES[eos if not use_h2o else 'SW96']}"
                     + ("" if not use_h2o else " → Duan & Zhang (2006) with H₂O") + f"; T: {t_desc}; crust: {c_desc}")
    if "e2_res" not in ss:
        right.info("Set the uncertainties, then run the simulations.")
        return
    av, allr, figs, src, desc = ss.e2_res
    with right:
        st.subheader("Results")
        st.caption(desc)
        num_src = [c for c in src.columns if pd.to_numeric(src[c], errors="coerce").notna().any()]
        plot = pd.concat([av, src.add_prefix("in: ")], axis=1)
        dcol_av = "SingleCalc_D_km" if "SingleCalc_D_km" in av else "Mean_MC_D_km"
        pcol_av = "SingleCalc_P_kbar" if "SingleCalc_P_kbar" in av else "Mean_MC_P_kbar"
        a, b, c = st.columns(3)
        xopts = [f"in: {c_}" for c_ in num_src]
        xc = a.selectbox("x axis", xopts, index=xopts.index("in: Fo") if "in: Fo" in xopts else 0, key="e2_x")
        yc = b.selectbox("y axis", ["Depth (km)", "Pressure (kbar)"], key="e2_y")
        cc = c.selectbox("Colour by", [None] + [f"in: {c_}" for c_ in src.columns], key="e2_c",
                         format_func=lambda v: "(none)" if v is None else v)
        ycol, ecol = ((dcol_av, "std_dev_MC_D_km_from_percentile" if "std_dev_MC_D_km_from_percentile" in av
                       else "std_dev_MC_D_km") if yc.startswith("Depth") else
                      (pcol_av, "std_dev_MC_P_kbar_from_percentile" if "std_dev_MC_P_kbar_from_percentile" in av
                       else "std_dev_MC_P_kbar"))
        plot = plot.assign(**{xc: pd.to_numeric(plot[xc], errors="coerce")})
        if cc is not None:
            plot[cc] = plot[cc].astype(str)
        eos_chart(plot, xc, ycol, yerr=ecol, color=cc, reverse_y=True, ytitle=f"{yc} ± 1σ",
                  tooltip=[alt.Tooltip(f"{ycol}:Q", format=".3f"), alt.Tooltip(f"{ecol}:Q", format=".3f")]
                  + ([alt.Tooltip(av.columns[0])] if len(av.columns) else []))
        if figs:
            with st.expander(f"Simulations for {ss.get('e2_fig_name', 'one inclusion')} (DiadFit figure)"):
                show_figs(figs)
        st.dataframe(av, hide_index=True)
        c1, c2 = st.columns(2)
        c1.download_button("Download averages (Excel)", to_excel({"MC_Av": pd.concat([av, src.add_prefix("in: ")], axis=1)}),
                           file_name="FI_MonteCarlo_averages.xlsx", type="primary", key="e2_dl1")
        c2.download_button(f"Download all {len(allr):,} simulations (CSV)", allr.to_csv(index=False).encode(),
                           file_name="FI_MonteCarlo_all.csv", key="e2_dl2")


def eos_microthermometry():
    st.markdown("Microthermometry with the Span & Wagner (1996) liquid–vapour curve (Example 5a): density from the "
                "homogenisation temperature, its uncertainty, and the densities of coexisting liquid and gas.")
    if not _has_coolprop():
        st.warning("These calculations need the CoolProp package (`conda install -c conda-forge coolprop`, then "
                   "restart the app).")
        return
    t1, t2, t3 = st.tabs(["Density from homogenisation", "Uncertainty in one measurement",
                          "Liquid and gas at room temperature"])
    with t1:
        _eos_microthermometry_t1()
    with t2:
        _eos_microthermometry_t2()
    with t3:
        _eos_microthermometry_t3()


def _eos_microthermometry_t1():
    left, right = st.columns([1, 1.5], gap="large")
    with left:
        df, sig = eos_data("e3", pd.DataFrame({"Sample": ["FI1"], "T_h_C": [-18.0], "homog_to": ["L"]}),
                           ["Homog"])
        if df is None or not len(df):
            return
        a, b, c = st.columns(3)
        with a:
            tcol = col_pick(df, "Homogenisation T column (°C)", ["homog", "t_h", "th", "temp"], f"e3_t_{sig}")
        with b:
            hcol = col_pick(df, "Homogenises to (L/V) column", ["homog_to", "to", "phase"], f"e3_h_{sig}",
                            optional=True, numeric=False)
        with c:
            scol = col_pick(df, "Sample column", ["sample", "name", "id"], f"e3_s_{sig}", optional=True,
                            numeric=False)
        h_all = None
        if hcol is None:
            h_all = st.radio("All homogenise to", ["L", "V"], horizontal=True, key="e3_hall",
                             format_func={"L": "Liquid", "V": "Vapour"}.get)
    th = num_col(df, tcol)
    ok = th.notna().to_numpy()
    if not ok.any():
        right.info("Enter homogenisation temperatures.")
    else:
        hom = (df[hcol].astype(str).str.strip().str.upper().str[0] if hcol is not None
               else pd.Series([h_all] * len(df)))[ok].reset_index(drop=True)
        sid = (df[scol].astype(str) if scol is not None else pd.Series([f"{i + 1}" for i in range(len(df))]))[ok]
        try:
            res, _, _ = call(pf.calculate_CO2_density_homog_T, T_h_C=th[ok].reset_index(drop=True),
                             Sample_ID=sid.reset_index(drop=True), homog_to=hom, EOS="SW96")
        except Exception as e:
            right.error(f"Calculation failed: {type(e).__name__}: {e}")
            res = None
        if res is not None:
            with right:
                if len(res) == 1:
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Bulk density", f"{res['Bulk_gcm3'].iloc[0]:.4f} g/cm³")
                    m2.metric("Liquid", f"{res['Liq_gcm3'].iloc[0]:.4f} g/cm³")
                    m3.metric("Gas", f"{res['Gas_gcm3'].iloc[0]:.4f} g/cm³")
                else:
                    eos_chart(res.assign(homog_to=res["homog_to"].astype(str)), "T_h_C", "Bulk_gcm3",
                              color="homog_to", xtitle="Homogenisation T (°C)", ytitle="Bulk density (g/cm³)",
                              tooltip=["Sample_ID", alt.Tooltip("Bulk_gcm3:Q", format=".4f"), "homog_to"])
                st.caption("Above 31 °C (the critical point) there is no liquid–vapour boundary. To get "
                           "pressures and depths, copy the bulk densities into **Pressure and depth**.")
                st.dataframe(res, hide_index=True)
                st.download_button("Download (Excel)", to_excel({"Microthermometry": res}),
                                   file_name="Microthermometry_densities.xlsx", key="e3_dl")


def _eos_microthermometry_t2():
    left, right = st.columns([1, 1.5], gap="large")
    with left:
        th1 = st.number_input("Homogenisation T (°C)", value=-30.0, step=0.5, key="e3m_t")
        hto = st.radio("Homogenises to", ["L", "V"], horizontal=True, key="e3m_h",
                       format_func={"L": "Liquid", "V": "Vapour"}.get)
        a, b, c = st.columns(3)
        err = a.number_input("± (°C)", value=0.3, min_value=0.0, step=0.1, key="e3m_e",
                             help="E.g. the stage calibration, or how sure you are when the bubble vanished.")
        dist = b.selectbox("Distribution", ["normal", "uniform"], key="e3m_d")
        n = int(c.number_input("Simulations", value=1000, min_value=100, max_value=20000, step=100, key="e3m_n"))
    try:
        (av, allr), _, _ = call(pf.propagate_microthermometry_uncertainty, T_h_C=th1, Sample_ID="FI",
                                error_T_h_C=err, N_dup=n, EOS="SW96", homog_to=hto, error_dist_T_h_C=dist,
                                error_type_T_h_C="Abs")
    except Exception as e:
        right.error(f"Calculation failed: {type(e).__name__}: {e}")
        return
    with right:
        st.dataframe(av, hide_index=True)
        long = pd.concat([pd.DataFrame({"value": allr[c_], "quantity": lab}) for c_, lab in
                          (("T_h_C", "Input T (°C)"), ("Liq_gcm3", "Liquid (g/cm³)"), ("Gas_gcm3", "Gas (g/cm³)"))])
        st.altair_chart(alt.Chart(long).mark_bar().encode(
            x=alt.X("value:Q", bin=alt.Bin(maxbins=30), title=None), y=alt.Y("count():Q", title="Simulations"),
        ).properties(height=180, width=200).facet(column=alt.Column("quantity:N", title=None))
            .resolve_scale(x="independent"), width="content")


def _eos_microthermometry_t3():
    left, right = st.columns([1, 1.5], gap="large")
    with left:
        lo, hi = st.slider("Temperature range (°C)", min_value=-50.0, max_value=31.0, value=(17.0, 28.0), step=0.5,
                           key="e3r_rng")
        t_one = st.number_input("Room temperature (°C)", value=20.0, step=0.5, key="e3r_t")
    try:
        temps = np.linspace(lo, hi, 50)
        curve, _, _ = call(pf.calculate_CO2_density_homog_T, T_h_C=temps, EOS="SW96")
        one, _, _ = call(pf.calculate_CO2_density_homog_T, T_h_C=t_one, EOS="SW96")
    except Exception as e:
        right.error(f"Calculation failed: {type(e).__name__}: {e}")
        return
    with left:
        st.metric("Liquid", f"{one['Liq_gcm3'].iloc[0]:.3f} g/cm³")
        st.metric("Gas", f"{one['Gas_gcm3'].iloc[0]:.3f} g/cm³")
        st.caption("For a bubble denser than the critical density analysed at room temperature, the Raman only "
                   "sees the gas (DeVitre et al. 2023, Volcanica).")
    with right:
        long = pd.concat([pd.DataFrame({"T (°C)": curve["T_h_C"], "Density (g/cm³)": curve[c_], "Phase": lab})
                          for c_, lab in (("Liq_gcm3", "Liquid"), ("Gas_gcm3", "Gas"))])
        st.altair_chart(alt.Chart(long).mark_line().encode(
            x="T (°C):Q", y="Density (g/cm³):Q",
            color=alt.Color("Phase:N", scale=alt.Scale(range=["#d62728", "#1f77b4"]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("T (°C):Q", format=".1f"), alt.Tooltip("Density (g/cm³):Q", format=".4f")]
        ).properties(height=320).interactive(), width="stretch")


def _parse_list(text, default):
    try:
        vals = [float(v) for v in re.split(r"[,;\s]+", text.strip()) if v]
        return vals or default
    except ValueError:
        st.error("Enter numbers separated by commas.")
        return default


def eos_ptd():
    st.markdown("Pressure, temperature and CO₂ density are linked by the equation of state: from any two you can "
                "calculate the third (Examples 5a and 5b). Results are shown for both equations of state.")
    cp = _has_coolprop()
    eos_list = ["SW96", "SP94"] if cp else ["SP94"]
    st.subheader("Calculator")
    what = st.radio("Calculate", ["Pressure", "Density", "Temperature"], horizontal=True, key="e4_what",
                    format_func={"Pressure": "Pressure (from density and T)", "Density": "Density (from P and T)",
                                 "Temperature": "Temperature (from density and P)"}.get)
    c = st.columns(4)
    rho = c[0].number_input("CO₂ density (g/cm³)", value=0.5, step=0.05, format="%.4f", key="e4_rho",
                            disabled=what == "Density")
    t_c = c[1].number_input("Temperature (°C)", value=1150.0, step=10.0, key="e4_t",
                            disabled=what == "Temperature")
    p = c[2].number_input("Pressure (kbar)", value=1.0, step=0.1, format="%.4f", key="e4_p",
                          disabled=what == "Pressure")
    cols = st.columns(len(eos_list) + 1)
    for col, eos in zip(cols, eos_list):
        try:
            if what == "Pressure":
                r, _, _ = call(pf.calculate_P_for_rho_T, CO2_dens_gcm3=rho, T_K=t_c + 273.15, EOS=eos)
                col.metric(EOS_NAMES[eos], f"{float(r['P_kbar'].iloc[0]):.4f} kbar",
                           help=f"{float(r['P_MPa'].iloc[0]):.2f} MPa")
            elif what == "Density":
                r, _, _ = call(pf.calculate_rho_for_P_T, P_kbar=p, T_K=t_c + 273.15, EOS=eos)
                col.metric(EOS_NAMES[eos], f"{float(np.ravel(r)[0]):.4f} g/cm³")
            else:
                r, _, _ = call(pf.calculate_T_for_rho_P, CO2_dens_gcm3=rho, P_kbar=p, EOS=eos)
                t_k = float(np.ravel(r)[0])
                col.metric(EOS_NAMES[eos], f"{t_k - 273.15:.1f} °C", help=f"{t_k:.2f} K")
        except Exception as e:
            col.error(f"{eos}: {type(e).__name__}: {e}")
    if not cp:
        st.caption("Install CoolProp for Span & Wagner (1996).")

    st.divider()
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Isochores (Example 5a)")
        dens = _parse_list(st.text_input("CO₂ densities (g/cm³)", "0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1",
                                         key="e4_iso_d"), [0.5])
        tr = st.slider("Temperature range (°C)", 32, 2000, (34, 2000), key="e4_iso_t")
        both = st.checkbox("Compare both equations of state (dashed: Sterner & Pitzer)", value=False,
                           key="e4_iso_both", disabled=len(eos_list) < 2)
        T = np.linspace(tr[0], tr[1], 80) + 273.15
        rows = []
        for e in (eos_list if both else eos_list[:1]):
            for d in dens:
                try:
                    r, _, _ = call(pf.calculate_P_for_rho_T, CO2_dens_gcm3=d, T_K=pd.Series(T), EOS=e)
                    rows.append(pd.DataFrame({"T (°C)": T - 273.15, "P (kbar)": np.asarray(r["P_kbar"], float),
                                              "Density": f"{d:g}", "EOS": e}))
                except Exception:
                    pass
        if rows:
            iso = pd.concat(rows)
            st.altair_chart(alt.Chart(iso).mark_line().encode(
                x="T (°C):Q", y=alt.Y("P (kbar):Q"),
                color=alt.Color("Density:N", sort=[f"{d:g}" for d in dens], scale=alt.Scale(scheme="plasma"),
                                legend=alt.Legend(title="g/cm³", orient="right")),
                strokeDash=alt.StrokeDash("EOS:N", legend=None),
                tooltip=["Density", "EOS", alt.Tooltip("T (°C):Q", format=".0f"), alt.Tooltip("P (kbar):Q", format=".3f")]
            ).properties(height=340).interactive(), width="stretch")
    with right:
        st.subheader("Density against pressure (Example 5b)")
        temps = _parse_list(st.text_input("Temperatures (°C)", "1000, 1100, 1200, 1300", key="e4_dp_t"), [1200.0])
        pr = st.slider("Pressure range (kbar)", 0.0, 30.0, (0.0, 20.0), step=0.5, key="e4_dp_p")
        crho = st.number_input("Crustal density for the depth scale (kg/m³)", value=2700.0, step=50.0, key="e4_dp_rho")
        Pk = np.linspace(max(pr[0], 0.001), pr[1], 120)
        rows = []
        for tc in temps:
            try:
                r, _, _ = call(pf.calculate_rho_for_P_T, P_kbar=pd.Series(Pk), T_K=tc + 273.15, EOS=eos_list[0])
                rows.append(pd.DataFrame({"P (kbar)": Pk, "Depth (km)": 1e5 * Pk / (9.81 * crho),
                                          "Density (g/cm³)": np.asarray(r, float), "T": f"{tc:g} °C"}))
            except Exception:
                pass
        if rows:
            dp = pd.concat(rows)
            st.altair_chart(alt.Chart(dp).mark_line().encode(
                x=alt.X("P (kbar):Q"), y=alt.Y("Density (g/cm³):Q"),
                color=alt.Color("T:N", sort=[f"{t:g} °C" for t in temps], scale=alt.Scale(scheme="reds"),
                                legend=alt.Legend(title=None, orient="top")),
                tooltip=["T", alt.Tooltip("P (kbar):Q", format=".2f"), alt.Tooltip("Depth (km):Q", format=".1f"),
                         alt.Tooltip("Density (g/cm³):Q", format=".3f")]
            ).properties(height=340).interactive(), width="stretch")
            st.caption(f"{EOS_NAMES[eos_list[0]]}. Depth at {crho:g} kg/m³: 1 kbar ≈ {1e5 / (9.81 * crho):.2f} km "
                       "(shown when you hover).")


def eos_h2o():
    st.markdown("Fluids trapped in inclusions usually contain some H₂O as well as CO₂. If the H₂O is lost (or sits "
                "as a film), the CO₂ density measured today underestimates the pressure. These use the H₂O–CO₂ "
                "equation of state of Duan & Zhang (2006), as corrected by Yoshimura et al. (2023) (Example 5f).")
    t1, t2, t3 = st.tabs(["Entrapment pressure with H₂O", "How much does H₂O matter?", "Properties of a mixed fluid"])
    with t1:
        _eos_h2o_t1()
    with t2:
        _eos_h2o_t2()
    with t3:
        _eos_h2o_t3()

def _eos_h2o_t1():
    left, right = st.columns([1, 1.5], gap="large")
    with left:
        df, sig = eos_data("e5", pd.DataFrame({"Sample": ["FI1"], "Density_g_cm3": [0.3]}),
                           ["FI_TC", "FI_kilauea", "FI_temps", "FI_basic"])
        if df is None or not len(df):
            return
        a, b = st.columns(2)
        with a:
            dcol = col_pick(df, "CO₂ density column (g/cm³)", ["dens"], f"e5_d_{sig}")
        with b:
            scol = col_pick(df, "Sample column", ["sample", "file", "name"], f"e5_s_{sig}", optional=True,
                            numeric=False)
        t_k, t_desc = temp_input(df, "e5_t", sig, default_C=1200.0)
        hcol = _guess(df.columns, ["xh2o"])
        how = st.radio("XH₂O", ["One value", "From a column", "From melt inclusions (iterate)"],
                       index=1 if hcol else 0, horizontal=True, key=f"e5_xh_{sig}",
                       help="Melt inclusions: fit XH₂O against saturation pressure, then iterate pressure and "
                            "XH₂O for each fluid inclusion (Example 5f).")
        xh, mi_fit = None, None
        if how == "One value":
            xh = st.number_input("XH₂O (molar)", value=0.1, min_value=0.0, max_value=1.0, step=0.01, key="e5_x1")
        elif how == "From a column":
            xh = num_col(df, col_pick(df, "XH₂O column", ["xh2o"], f"e5_xc_{sig}"))
        else:
            st.markdown("**Melt inclusions**: saturation pressure and XCO₂ (e.g. from VESIcal)")
            mi, msig = eos_data("e5mi", eos_example("MI_XH2O").head(0), ["MI_XH2O"])
            if mi is None or not len(mi):
                st.info("Add melt inclusion data, or pick the example.")
                return
            a, b = st.columns(2)
            with a:
                pcol = col_pick(mi, "Saturation pressure column", ["sat p", "press", "p_"], f"e5_mp_{msig}")
                punit = st.radio("Unit", ["bar", "MPa", "kbar"], horizontal=True, key=f"e5_mu_{msig}",
                                 index=0 if "bar" in str(pcol).lower() and "kbar" not in str(pcol).lower() else 1)
            with b:
                xcol = col_pick(mi, "XCO₂ column (fluid, molar)", ["xco2"], f"e5_mx_{msig}")
                deg = int(st.number_input("Polynomial degree", value=3, min_value=1, max_value=5, key="e5_deg"))
            rng = st.slider("Fit melt inclusions between (MPa)", 0.0, 1000.0, (10.0, 100.0), step=5.0, key="e5_rng",
                            help="The pressure range your fluid inclusions cover.")
            mp = num_col(mi, pcol) * {"bar": 0.1, "MPa": 1.0, "kbar": 100.0}[punit]
            mx = 1 - num_col(mi, xcol)
            sel = mp.between(*rng) & mx.notna()
            if sel.sum() <= deg:
                st.error("Not enough melt inclusions in that pressure range for this polynomial.")
                return
            mi_fit = np.poly1d(np.polyfit(mp[sel], mx[sel], deg))
            px = np.linspace(rng[0], rng[1], 100)
            st.altair_chart(alt.layer(
                alt.Chart(pd.DataFrame({"P (MPa)": mp[sel], "XH₂O": mx[sel]})).mark_point(color="#d62728", size=20)
                .encode(x="P (MPa):Q", y="XH₂O:Q"),
                alt.Chart(pd.DataFrame({"P (MPa)": px, "XH₂O": mi_fit(px)})).mark_line(color="black")
                .encode(x="P (MPa):Q", y="XH₂O:Q")).properties(height=200), width="stretch")
            n_it = int(st.number_input("Iterations", value=10, min_value=1, max_value=50, key="e5_it"))
        t_amb = st.number_input("Room temperature (°C)", value=37.0, step=1.0, key="e5_amb",
                                help="Temperature at which the density was measured (T_K_ambient in DiadFit).")
        rho = num_col(df, dcol)
        ok = (rho.notna() & t_k.notna()).to_numpy()
        go = st.button(f"Calculate {int(ok.sum())} pressures", type="primary", key="e5_go", disabled=not ok.any())
    if go:
        r_ok, t_ok = rho[ok].reset_index(drop=True), t_k[ok].reset_index(drop=True)
        try:
            with right, st.spinner("Calculating (the mixed-fluid EOS is slow)..."):
                if mi_fit is None:
                    x_ok = xh[ok].reset_index(drop=True) if isinstance(xh, pd.Series) else xh
                    res, _, _ = call(pf.calculate_entrapment_P_XH2O, XH2O=x_ok, CO2_dens_gcm3=r_ok, T_K=t_ok,
                                     T_K_ambient=t_amb + 273.15)
                else:
                    res, _, _ = call(pf.calculate_entrapment_P_XH2O, XH2O=0, CO2_dens_gcm3=r_ok, T_K=t_ok,
                                     T_K_ambient=t_amb + 273.15)
                    P = res["P_kbar_mixCO2_DZ06_Hloss"] * 100
                    bar = st.progress(0.0)
                    for it in range(n_it):
                        x_it = pd.Series(np.clip(mi_fit(P), 0, 0.99))
                        res, _, _ = call(pf.calculate_entrapment_P_XH2O, XH2O=x_it, CO2_dens_gcm3=r_ok, T_K=t_ok,
                                         T_K_ambient=t_amb + 273.15)
                        P = res["P_kbar_mixCO2_DZ06_Hloss"] * 100
                        bar.progress((it + 1) / n_it, text=f"Iteration {it + 1} of {n_it}")
                    bar.empty()
        except Exception as e:
            right.error(f"Calculation failed: {type(e).__name__}: {e}")
            return
        sid = (df[scol].astype(str) if scol is not None else pd.Series([f"{i + 1}" for i in range(len(df))]))[ok]
        res.insert(0, "Sample", sid.reset_index(drop=True))
        ss.e5_res = (res, f"T: {t_desc}; XH₂O: {how.lower()}")
    if "e5_res" not in ss:
        right.info("Choose XH₂O, then calculate.")
        return
    res, desc = ss.e5_res
    with right:
        st.caption(desc)
        if len(res) == 1:
            m = st.columns(3)
            m[0].metric("Pure CO₂ (SW96)", f"{res['P_kbar_pureCO2_SW96'].iloc[0]:.3f} kbar")
            m[1].metric("With H₂O, H lost", f"{res['P_kbar_mixCO2_DZ06_Hloss'].iloc[0]:.3f} kbar")
            m[2].metric("With H₂O, no H loss", f"{res['P_kbar_mixCO2_DZ06_no_Hloss'].iloc[0]:.3f} kbar")
        else:
            long = pd.concat([pd.DataFrame({"Sample": res["Sample"], "CO₂ density": res["CO2_dens_gcm3"],
                                            "P (kbar)": res[c_], "Calculation": lab, "XH2O": res["XH2O"]})
                              for c_, lab in (("P_kbar_pureCO2_DZ06", "Pure CO₂ (DZ06)"),
                                              ("P_kbar_mixCO2_DZ06_Hloss", "With H₂O, H lost"),
                                              ("P_kbar_mixCO2_DZ06_no_Hloss", "With H₂O, no H loss"))])
            st.altair_chart(alt.Chart(long).mark_point(filled=True, size=45).encode(
                x=alt.X("CO₂ density:Q", title="CO₂ density (g/cm³)"), y="P (kbar):Q",
                color=alt.Color("Calculation:N", legend=alt.Legend(orient="top", title=None)),
                tooltip=["Sample", "Calculation", alt.Tooltip("P (kbar):Q", format=".3f"),
                         alt.Tooltip("XH2O:Q", format=".3f")]).properties(height=320).interactive(),
                width="stretch")
            ratio = res["P Mix_Hloss/P Pure DZ06"]
            st.caption(f"With H loss, pressures are {100 * (ratio.min() - 1):.0f}–{100 * (ratio.max() - 1):.0f}% "
                       "higher than for pure CO₂.")
        st.dataframe(res, hide_index=True)
        st.download_button("Download (Excel)", to_excel({"Entrapment_P_XH2O": res}),
                           file_name="FI_pressure_XH2O.xlsx", key="e5_dl")


def _eos_h2o_t2():
    left, right = st.columns([1, 1.5], gap="large")
    with left:
        dens = _parse_list(st.text_input("CO₂ densities (g/cm³)", "0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.1", key="e5s_d"),
                           [0.3])
        xmax = st.number_input("Highest XH₂O", value=0.2, min_value=0.01, max_value=0.9, step=0.05, key="e5s_x")
        tc = st.number_input("Temperature (°C)", value=1200.0, step=10.0, key="e5s_t")
        go2 = st.button("Calculate", type="primary", key="e5s_go")
    if go2:
        X = np.linspace(0.0001, xmax, 25)
        rows = []
        with right, st.spinner("Calculating..."):
            for d in dens:
                try:
                    r, _, _ = call(pf.calculate_entrapment_P_XH2O, XH2O=pd.Series(X), CO2_dens_gcm3=d,
                                   T_K=tc + 273.15)
                    rows.append(pd.DataFrame({"XH2O": X, "ratio": np.asarray(r["P Mix_Hloss/P Pure DZ06"], float),
                                              "Density": f"{d:g}"}))
                except Exception as e:
                    st.warning(f"{d:g} g/cm³: {type(e).__name__}: {e}")
        ss.e5s_res = (pd.concat(rows) if rows else pd.DataFrame(), dens, tc)
    if "e5s_res" in ss and len(ss.e5s_res[0]):
        sens, dens_done, tc_done = ss.e5s_res
        with right:
            st.altair_chart(alt.Chart(sens).mark_line().encode(
                x=alt.X("XH2O:Q", title="XH₂O (molar)"),
                y=alt.Y("ratio:Q", title="P mixed EOS / P pure EOS", scale=alt.Scale(zero=False)),
                color=alt.Color("Density:N", sort=[f"{d:g}" for d in dens_done], scale=alt.Scale(scheme="plasma"),
                                legend=alt.Legend(title="g/cm³")),
                tooltip=["Density", alt.Tooltip("XH2O:Q", format=".3f"), alt.Tooltip("ratio:Q", format=".3f")]
            ).properties(height=340).interactive(), width="stretch")
            st.caption(f"At {tc_done:g} °C, assuming H is lost from the inclusion.")
    elif not go2:
        right.info("Choose densities and click Calculate.")


def _eos_h2o_t3():
    left, right = st.columns([1, 1.5], gap="large")
    with left:
        st.markdown("Molar volume, density, compressibility, fugacities and activities of an H₂O–CO₂ fluid at "
                    "known P, T and XH₂O, e.g. for experiments or melt inclusion vapour bubbles.")
        df, sig = eos_data("e6", pd.DataFrame({"Experiment": ["test"], "P_kbar": [3.0], "T_K": [1400.0],
                                               "XH2O": [0.2]}), ["ExpCond"])
        if df is None or not len(df):
            return
        a, b, c = st.columns(3)
        with a:
            pcol = col_pick(df, "Pressure column (kbar)", ["p_kbar", "press", "p"], f"e6_p_{sig}")
        with b:
            xcol = col_pick(df, "XH₂O column", ["xh2o"], f"e6_x_{sig}")
        with c:
            scol = col_pick(df, "Name column", ["exp", "sample", "name"], f"e6_s_{sig}", optional=True,
                            numeric=False)
        t_k, _ = temp_input(df, "e6_t", sig, default_C=1200.0, label="Temperature")
    P, X = num_col(df, pcol), num_col(df, xcol)
    ok = (P.notna() & X.notna() & t_k.notna()).to_numpy()
    if not ok.any():
        right.info("Enter P, T and XH₂O.")
        return
    try:
        with right, st.spinner("Calculating..."):
            res, _, _ = call(pf.calc_prop_knownP_EOS_DZ2006, P_kbar=P[ok].reset_index(drop=True),
                             T_K=t_k[ok].reset_index(drop=True), XH2O=X[ok].reset_index(drop=True))
    except Exception as e:
        right.error(f"Calculation failed: {type(e).__name__}: {e}")
        return
    if scol is not None:
        res.insert(0, str(scol), df[scol][ok].astype(str).to_numpy())
    with right:
        if len(res) == 1:
            m = st.columns(3)
            m[0].metric("Density", f"{res['Density (g/cm3)'].iloc[0]:.4f} g/cm³")
            m[1].metric("Molar volume", f"{res['Molar Volume (cm3/mol)'].iloc[0]:.2f} cm³/mol")
            m[2].metric("Compressibility", f"{res['Compressability_factor'].iloc[0]:.3f}")
        st.dataframe(res, hide_index=True)
        st.download_button("Download (Excel)", to_excel({"Mixed_fluid": res}), file_name="H2O_CO2_properties.xlsx",
                           key="e6_dl")


_EOS_EXAMPLES_CSV.update({
    "MI_Kilauea": """\
sample,Melt_dens,Melt_dens_err,Vol_%,CO2_dens_gcm3,CO2_dens_gcm3_std_Dev,CO2_Liq_meas,H2O_Liq_meas,PEC_amount
LL8_613b,2.72838,0.0818513,2.72342,0.0219765,0.000661755,28.9793,0.240274,16.6
LL8_615,2.70575,0.0811724,4.25414,0.0229125,0.00600328,37.4952,0.238325,30.59
LL8_617_a,2.71694,0.0815081,3.99623,0.0290497,0.000520617,41.3023,0.23559,30.02
LL8_623_b,2.72843,0.0818528,5.11012,0.0522248,0.0095786,23.8372,0.216237,26.68
LL8_626,2.71456,0.0814368,5.64521,0.0299964,0.00896348,5.66059,0.228748,27.81
LL8_404_a,2.72421,0.0817264,4.44581,0.0356787,0.00850623,42.8681,0.228331,28.09
LL8_404_b,2.71756,0.0815269,4.66199,0.0355175,0.00409542,40.9891,0.231476,28.95
LL8_610,2.72413,0.081724,4.85425,0.0574888,0.00595885,128.042,0.222556,29.96
LL8_612_a,2.76951,0.0830853,2.48725,0.0689063,0.00805538,65.9511,0.236802,6.21
LL8_613_a,2.73434,0.0820302,4.0635,4.348e-05,0.00449382,45.8778,0.230183,21.59
LL8_617_b,2.70809,0.0812427,5.76386,0.0352777,0.00294095,18.2123,0.231093,31.49
LL8_624,2.72474,0.0817422,5.38416,0.0232989,0.00204806,54.5407,0.232717,23.17
LL8_630,2.7,0.081,3.71335,0.0689592,0.0203719,47.2053,0.232039,30.73
LL8_631a,2.75436,0.0826308,2.01065,0.0291704,0.0324617,121.338,0.225914,17.13
LL8_616_b,2.69946,0.0809837,6.26498,0.0350903,0.00797595,30.5127,0.240011,29.31
LL8_202_c,2.72102,0.0816305,4.91869,0.0200347,0.00176468,16.5961,0.237103,29.89
LL8_243_b,2.70732,0.0812195,4.30133,0.0266866,0.00781526,27.2092,0.226811,31.21
LL8_156,2.69365,0.0808095,4.88829,0.0399828,0.00518161,29.9893,0.254953,32.68
LL8_406,2.75923,0.0827769,2.47873,0.0336487,0.000158683,77.5172,0.228949,17.29
LL8_302,2.72283,0.0816849,4.50855,0.0514205,0.00265075,64.4428,0.212062,28
LL8_611,2.71478,0.0814434,4.15631,0.0417314,0.00435705,35.3943,0.232565,27.38
LL8_616_a,2.71099,0.0813297,4.07417,0.0384565,0.0051231,38.8708,0.233854,28.15
LL8_606,2.72793,0.0818378,5.74192,0.0315052,0.0110353,44.4156,0.230557,21.8
LL8_426,2.71713,0.0815138,6.35505,0.0274723,0.0113086,36.9443,0.220603,26.35
LL8_401,2.71494,0.0814482,5.70726,0.0331098,0.00340425,32.559,0.230367,28.39
LL8_400_a,2.72529,0.0817587,4.96487,0.0423563,0.00258115,41.6601,0.223382,27.38
LL8_280,2.72375,0.0817125,4.36207,0.0543268,0.0125976,34.9179,0.226633,21.86
LL8_300R,2.74934,0.0824801,6.00991,0.0135331,0.00698503,44.7026,0.245668,18.39
LL8_232,2.72428,0.0817283,5.81081,0.0308047,0.00492855,26.1936,0.238122,18.21
LL4_B,2.73856,0.0821569,1.65414,0.0501255,0.0028307,125.945,0.294431,11.88
LL4_25_A,2.70773,0.081232,4.25545,0.0457449,0.00910796,48.2176,0.293621,21.36
LL4_25_B,2.71362,0.0814087,7.56624,0.0504217,0.00945458,85.7141,0.293006,24.82
LL4_2,2.72931,0.0818794,3.2526,0.0392454,0.0078393,61.8307,0.316317,8.11
LL4_3,2.72076,0.0816228,3.77426,0.0472756,0.00495934,43.7682,0.277988,25.42
LL4_12,2.70531,0.0811592,5.87702,0.0431837,0.00921802,48.8168,0.290317,30.05
LL4_10,2.72756,0.0818268,5.03887,0.0359125,0.00263645,45.5102,0.286092,23.99
LL4_9,2.73896,0.0821689,2.24104,0.0668362,0.00434568,98.1892,0.31064,9.74
LL4_8,2.70177,0.0810532,4.09581,0.0539522,0.00524285,51.352,0.280436,29.41
LL4_23,2.72915,0.0818745,4.94546,0.040321,0.00261006,25.7044,0.286224,15.18
LL4_39c,2.77011,0.0831032,1.33993,0.0154706,0.00392585,113.246,0.294845,1.76
LL4_18b,2.7029,0.0810869,4.95631,0.037265,0.0118504,51.1209,0.270172,30.46
LL7_115_A,2.73136,0.0819409,3.87085,0.0204029,0.00438833,42.1326,0.232941,24.6
LL7_115_B,2.71799,0.0815396,4.8766,0.0230982,0.0117521,48.4538,0.234624,23.57
LL7_114,2.72834,0.0818503,5.16226,0.0330594,0.00240701,33.6507,0.218062,24.91
LL7_111_A,2.71162,0.0813486,5.7588,0.0350412,0.00448363,58.2096,0.231974,27.74
LL7_108,2.74807,0.082442,2.79957,0.0252257,0.0101657,18.5098,0.222506,13.75
LL7_203,2.72992,0.0818976,6.67321,0.0242843,0.00577436,74.8493,0.230676,25.36
LL7_248,2.72146,0.0816439,4.3257,0.0283407,0.0152739,47.7057,0.224735,24.16
LL7_287,2.74725,0.0824176,2.96569,0.0151786,0.00999618,48.8175,0.21606,14.55
LL7_290_C,2.72546,0.0817638,4.10369,0.0152827,0.00700866,32.5602,0.227264,21.67
LL7_290_B,2.73696,0.0821087,3.22593,0.0333245,0.00393107,25.8779,0.227243,18.94
LL7_111_B,2.71169,0.0813507,5.0616,0.0511482,0.00587234,56.8631,0.250219,27.8
LL4_13,2.77896,0.0833689,3.90156,0.0911113,0.00356129,192.766,0.284626,4.77
LL4_39a,2.76498,0.0829493,2.35021,-0.000706741,0.00788377,133.231,0.290326,3.17
LL7_116,2.72988,0.0818965,6.456,0.0295622,0.013747,49.7694,0.191784,21.7
LL7_282,2.71825,0.0815474,5.49378,0.0381476,0.0114967,57.0859,0.220879,28.17
""",
    "MI_noZ": """\
SampleID,Melt_x_um,Melt_y_um,VB_x_um,VB_y_um,CO2_dens_gcm3,err_CO2_dens_gcm3,melt_dens_kgm3,err_melt_dens_kgm3
Test_melt_1,50,33,10,15,0.03,0.01,2601,130.05
Test_melt_2,40,42,5,5,0.04,0.02,2603,130.15
Test_melt_3,30,50,6,5,0.05,0.01,2700,135
Test_melt_4,20,30,3,2.5,0.036,0.02,2606,130.3
Test_melt_5,100,21,11,12,0.042,0.015,2704,135.2
""",
})

# %% ----------------------------------------------------------------
# CO2 in melt inclusion vapour bubbles (Example 8a): the CO2 a bubble holds, as ppm of the melt, with Monte Carlo
# uncertainty from the bubble volume (vol% or x-y-z dimensions), bubble density and melt density.

EOS_EXAMPLE_LABELS.update({
    "MI_Kilauea": "Kīlauea 2018, Wieser et al. (2021): bubble vol% (Example 8a)",
    "MI_noZ": "Test inclusions with x and y dimensions only (Example 8a)",
})
BUB_PAGES = {"CO₂ in vapour bubbles": "bub_co2"}


def _num_or_col(df, label, key, sig, default, words, unit, help=None):
    """One value for all inclusions, or a column. Returns (Series, description)."""
    has = _guess(df.columns, words) is not None
    how = st.radio(label, ["From a column", "One value"], index=0 if has else 1, horizontal=True,
                   key=f"{key}_how_{sig}", help=help)
    if how == "One value":
        v = st.number_input(f"{label} ({unit})", value=float(default), key=key + "_v", format="%.5g")
        return pd.Series(v, index=range(len(df)), dtype=float), f"{v:g} {unit}"
    col = col_pick(df, f"{label} column", words, f"{key}_c_{sig}")
    return num_col(df, col), f"column {col}"


def bub_co2():
    st.markdown("How much CO₂ the vapour bubble holds, as ppm of the melt, to add back to the CO₂ measured in the "
                "glass. CO₂ (ppm) = 10⁴ × bubble vol% × bubble CO₂ density (g/cm³) / melt density (g/cm³). "
                "Uncertainties in bubble volume, bubble density (e.g. from repeated Raman analyses) and melt density "
                "(e.g. from DensityX) are propagated by Monte Carlo (Example 8a).")
    left, right = st.columns([1, 1.5], gap="large")
    with left:
        df, sig = eos_data("b1", pd.DataFrame({"Sample": ["MI1"], "Vol_%": [5.0], "CO2_dens_gcm3": [0.02],
                                               "Melt_dens_kgm3": [2700.0]}), ["MI_Kilauea", "MI_noZ"])
        if df is None or not len(df):
            return
        scol = col_pick(df, "Sample name column", ["sample", "name", "id"], f"b1_s_{sig}", optional=True,
                        numeric=False)

        st.markdown("**Bubble volume**")
        has_dims = _guess(df.columns, ["vb_x", "bub_x", "bubble_x"]) is not None
        vmode = st.radio("Bubble volume from", ["Bubble vol%", "Measured dimensions"], index=1 if has_dims else 0,
                         horizontal=True, key=f"b1_vmode_{sig}",
                         help="Dimensions are diameters of the inclusion and bubble, treated as ellipsoids.")
        kw = {}
        if vmode == "Bubble vol%":
            vol = num_col(df, col_pick(df, "Bubble vol% column", ["vol_%", "vol%", "vol"], f"b1_vol_{sig}"))
            eV = _err_input("bubble vol%", "b1_eV", 40, "vol%", type_default="Perc")
            st.caption("Optical estimates of bubble volume are typically uncertain by 30–50% (Example 8a).")
            if st.checkbox("Use a column for the vol% error instead", key="b1_eVc"):
                eV = (num_col(df, col_pick(df, "vol% error column", ["err", "vol"], f"b1_eVcol_{sig}")),) + eV[1:]
            kw.update(vol_perc_bub=vol, error_vol_perc_bub=eV[0], error_type_vol_perc_bub=eV[1],
                      error_dist_vol_perc_bub=eV[2])
            v_desc = "bubble vol%"
        else:
            c1, c2 = st.columns(2)
            with c1:
                mx = num_col(df, col_pick(df, "Inclusion x (µm)", ["melt_x", "mi_x"], f"b1_mx_{sig}"))
                my = num_col(df, col_pick(df, "Inclusion y (µm)", ["melt_y", "mi_y"], f"b1_my_{sig}"))
                mzc = col_pick(df, "Inclusion z (µm)", ["melt_z", "mi_z"], f"b1_mz_{sig}", optional=True)
            with c2:
                bx = num_col(df, col_pick(df, "Bubble x (µm)", ["vb_x", "bub_x"], f"b1_bx_{sig}"))
                by = num_col(df, col_pick(df, "Bubble y (µm)", ["vb_y", "bub_y"], f"b1_by_{sig}"))
                bzc = col_pick(df, "Bubble z (µm)", ["vb_z", "bub_z"], f"b1_bz_{sig}", optional=True)
            mz = num_col(df, mzc) if mzc is not None else (mx + my) / 2
            bz = num_col(df, bzc) if bzc is not None else (bx + by) / 2
            if mzc is None or bzc is None:
                st.caption("No z measured: z is taken as the mean of x and y.")
            a, b, c = st.columns(3)
            e_xy = a.number_input("± x and y", value=1.0, min_value=0.0, key="b1_exy")
            e_type = b.selectbox("As", ["Abs", "Perc"], format_func={"Abs": "µm", "Perc": "%"}.get, key="b1_et")
            e_dist = c.selectbox("Distribution", ["normal", "uniform"], key="b1_ed")
            zrule = st.radio("± z", ["Same as x and y", "Half the difference between x and y"],
                             index=1 if (mzc is None or bzc is None) else 0, horizontal=True, key="b1_ez",
                             help="When z wasn't measured, the x–y difference is a measure of how far from a "
                                  "sphere the inclusion is, and so of how uncertain z is.")
            if zrule.startswith("Half"):
                # measurement error and shape uncertainty combined in quadrature, so a round (x = y) inclusion still
                # gets the measurement error on z
                ex_m = e_xy if e_type == "Abs" else e_xy / 100 * mz
                ex_b = e_xy if e_type == "Abs" else e_xy / 100 * bz
                ez_m = np.sqrt(ex_m ** 2 + (0.5 * (mx - my)) ** 2)
                ez_b = np.sqrt(ex_b ** 2 + (0.5 * (bx - by)) ** 2)
                if e_type == "Perc":
                    ez_m, ez_b = 100 * ez_m / mz, 100 * ez_b / bz
                st.caption("± z = √(measurement error² + (½|x − y|)²), so round inclusions still get the "
                           "measurement error.")
            else:
                ez_m = ez_b = e_xy
            kw.update(vol_perc_bub=None, MI_x=mx, MI_y=my, MI_z=mz, VB_x=bx, VB_y=by, VB_z=bz,
                      error_MI_x=e_xy, error_MI_y=e_xy, error_MI_z=ez_m, error_VB_x=e_xy, error_VB_y=e_xy,
                      error_VB_z=ez_b, error_type_dimension=e_type, error_dist_dimension=e_dist)
            vol = 100 * (bx * by * bz) / (mx * my * mz)
            v_desc = "dimensions"

        st.markdown("**Bubble CO₂ density**")
        rb, rb_desc = _num_or_col(df, "Bubble density", "b1_rb", sig, 0.02, ["co2_dens", "dens_gcm3"], "g/cm³")
        eB = _err_input("bubble density", "b1_eB", 0.01, "g/cm³")
        if st.checkbox("Use a column for the bubble density error", key="b1_eBc",
                       value=_guess(df.columns, ["std", "err_co2"]) is not None):
            eB = (num_col(df, col_pick(df, "Bubble density error column", ["std", "err_co2", "err"],
                                       f"b1_eBcol_{sig}")),) + eB[1:]

        st.markdown("**Melt density**")
        rm, rm_desc = _num_or_col(df, "Melt density", "b1_rm", sig, 2700.0, ["melt_dens"], "g/cm³ or kg/m³")
        med = float(np.nanmedian(rm)) if rm.notna().any() else 2700.0
        m_unit = st.radio("Melt density unit", ["g/cm³", "kg/m³"], index=0 if med < 20 else 1, horizontal=True,
                          key=f"b1_mu_{sig}")
        eM = _err_input("melt density", "b1_eM", 80 if m_unit == "kg/m³" else 0.08, m_unit)
        if st.checkbox("Use a column for the melt density error", key="b1_eMc",
                       value=_guess(df.columns, ["melt_dens_err", "err_melt"]) is not None):
            eM = (num_col(df, col_pick(df, "Melt density error column", ["melt_dens_err", "err_melt", "err"],
                                       f"b1_eMcol_{sig}")),) + eM[1:]
        f = 1000.0 if m_unit == "g/cm³" else 1.0
        e_m = eM[0] * f if eM[1] == "Abs" else eM[0]

        glass = col_pick(df, "CO₂ measured in the glass (ppm), to add the bubble to (optional)",
                         ["co2_liq", "co2_glass", "co2_ppm"], f"b1_gl_{sig}", optional=True)
        a, b = st.columns(2)
        n_dup = int(a.number_input("Simulations per inclusion", value=1000, min_value=100, max_value=20000,
                                   step=100, key="b1_n"))
        clip = b.checkbox("Don't let simulated values go below zero", value=False, key="b1_clip",
                          help="DiadFit's neg_values=False: negative simulated volumes and densities are set to "
                               "~0. Off (the default, as in Example 8a) keeps them, which can give negative CO₂ "
                               "in a few simulations when uncertainties are large.")
        ok = (vol.notna() & rb.notna() & rm.notna()).to_numpy()
        names = (df[scol].astype(str) if scol is not None else pd.Series([f"MI {i + 1}" for i in range(len(df))]))
        names = names[ok].reset_index(drop=True)
        fig_i = st.selectbox("Show the simulations for", range(len(names)), format_func=lambda i: names.iloc[i],
                             key=f"b1_fig_{sig}") if len(names) else 0
        go = st.button(f"Run {int(ok.sum()) * n_dup:,} simulations", type="primary", key="b1_go",
                       disabled=not ok.any())

    if go:
        def sel(v):
            return v[ok].reset_index(drop=True) if isinstance(v, pd.Series) else v
        args = {k_: sel(v_) for k_, v_ in kw.items()}
        args.update(sample_ID=names, N_dup=n_dup, CO2_bub_dens_gcm3=sel(rb), melt_dens_kgm3=sel(rm) * f,
                    error_CO2_bub_dens_gcm3=sel(eB[0]), error_type_CO2_bub_dens_gcm3=eB[1],
                    error_dist_CO2_bub_dens_gcm3=eB[2], error_melt_dens_kgm3=sel(e_m) if isinstance(e_m, pd.Series)
                    else e_m, error_type_melt_dens_kgm3=eM[1], error_dist_melt_dens_kgm3=eM[2],
                    plot_figure=False, fig_i=0, neg_values=not clip)
        with right, st.spinner("Running simulations..."):
            try:
                (av, allr, _), _, _ = call(pf.propagate_CO2_in_bubble, **args)
            except Exception as e:
                st.error(f"Simulation failed: {type(e).__name__}: {e}")
                return
            # The figure from a run of the chosen inclusion alone: DiadFit before the fig_i fix always drew the
            # first inclusion's simulations.
            one = {k_: (v_.iloc[[int(fig_i)]].reset_index(drop=True) if isinstance(v_, pd.Series) else v_)
                   for k_, v_ in args.items()}
            one.update(plot_figure=True, fig_i=0)
            try:
                _, figs, _ = call(pf.propagate_CO2_in_bubble, _dpi=90, **one)
            except Exception:
                figs = []
        av = av.reset_index(drop=True)
        av.insert(1, "Bubble_vol_%", sel(vol).to_numpy())
        if glass is not None:
            g = sel(num_col(df, glass)).to_numpy()
            av["CO2_glass_ppm"] = g
            av["CO2_total_ppm (glass + bubble, no MC)"] = g + av["CO2_eq_in_melt_noMC"]
            av["CO2_total_ppm_16th"] = g + av["16th_quantile_melt_ppm"]
            av["CO2_total_ppm_84th"] = g + av["84th_quantile_melt_ppm"]
        ss.b1_res = (av, allr, figs, names.iloc[int(fig_i)],
                     f"Volume from {v_desc}; bubble density {rb_desc}; melt density {rm_desc} ({m_unit}); "
                     f"{n_dup:,} simulations each" + ("; negative values clipped" if clip else ""))
    if "b1_res" not in ss:
        right.info("Set the uncertainties, then run the simulations.")
        return
    av, allr, figs, fig_name, desc = ss.b1_res
    with right:
        st.subheader("Results")
        st.caption(desc)
        m1, m2, m3 = st.columns(3)
        m1.metric("Inclusions", len(av))
        m2.metric("Median bubble CO₂", f"{av['CO2_eq_in_melt_noMC'].median():.0f} ppm")
        rel = (av["std_MC_IQR_CO2_equiv_melt_ppm"] / av["CO2_eq_in_melt_noMC"]).replace([np.inf, -np.inf], np.nan)
        m3.metric("Median 1σ", f"{100 * rel.median():.0f}%")
        has_g = "CO2_glass_ppm" in av
        long = [av.assign(what="Bubble only", y=av["CO2_eq_in_melt_noMC"], lo=av["16th_quantile_melt_ppm"],
                          hi=av["84th_quantile_melt_ppm"])]
        if has_g:
            long.append(av.assign(what="Glass + bubble", y=av["CO2_total_ppm (glass + bubble, no MC)"],
                                  lo=av["CO2_total_ppm_16th"], hi=av["CO2_total_ppm_84th"]))
        plot = pd.concat(long)
        xopt = ["Bubble_vol_%"] + (["CO2_glass_ppm"] if has_g else [])
        xc = st.selectbox("x axis", xopt, key="b1_x", format_func={"Bubble_vol_%": "Bubble vol%",
                                                                    "CO2_glass_ppm": "CO₂ in glass (ppm)"}.get)
        base = alt.Chart(plot)
        st.altair_chart(alt.layer(
            base.mark_rule(color="grey").encode(x=f"{xc}:Q", y="lo:Q", y2="hi:Q"),
            base.mark_point(filled=True, size=60, stroke="black", strokeWidth=0.5).encode(
                x=alt.X(f"{xc}:Q", title={"Bubble_vol_%": "Bubble vol%", "CO2_glass_ppm": "CO₂ in glass (ppm)"}[xc]),
                y=alt.Y("y:Q", title="CO₂ (ppm), 16th–84th percentile bars"),
                color=alt.Color("what:N", legend=alt.Legend(orient="top", title=None),
                                scale=alt.Scale(range=["#d62728", "#1f77b4"])),
                tooltip=["Filename", "what", alt.Tooltip("y:Q", format=".0f"), alt.Tooltip("lo:Q", format=".0f"),
                         alt.Tooltip("hi:Q", format=".0f")])
        ).properties(height=340).interactive(), width="stretch")
        if figs:
            with st.expander(f"Simulations for {fig_name} (DiadFit figure)"):
                show_figs(figs)
        st.caption("CO2_eq_in_melt_noMC is the value from the measured inputs. The 1σ "
                   "(std_MC_IQR) is half the 16th–84th percentile range of the simulations, which suits skewed "
                   "distributions.")
        st.dataframe(av, hide_index=True)
        c1, c2 = st.columns(2)
        c1.download_button("Download results (Excel)", to_excel({"Bubble_CO2": av}), file_name="Bubble_CO2.xlsx",
                           type="primary", key="b1_dl")
        c2.download_button(f"Download all {len(allr):,} simulations (CSV)", allr.to_csv(index=False).encode(),
                           file_name="Bubble_CO2_all_simulations.csv", key="b1_dl2")


# %% ----------------------------------------------------------------
# layout

TOOL_SECTIONS = {"eos": "eos_page", "bub": "bub_page"}  # sidebar sections outside the fitting workflow


def _open_tool(tool):
    """A page in a tool section was picked: show it, and clear the other selections so only one item is marked."""
    if ss.get(TOOL_SECTIONS[tool]):
        ss.tool = tool
        for k in ("page", "qpage"):
            if ss.get(k) is not None:
                ss["_last_" + k] = ss[k]
            ss[k] = None
        for other, key in TOOL_SECTIONS.items():
            if other != tool:
                ss[key] = None


def _close_tool():
    """A workflow step was picked: leave the tool pages."""
    ss.tool = None
    for key in TOOL_SECTIONS.values():
        ss[key] = None


with st.sidebar:
    st.title("DiadFit")
    st.divider()
    st.title("Fermi diad fitting")
    st.caption("Raman spectra of CO₂ from WITEC, Renishaw or HORIBA instruments")
    mode = st.radio("Mode", ["Full workflow", QUICK], key="mode", horizontal=True, on_change=_close_tool,
                    help="Quick peak fitting: approximate densities with one set of fit settings and an average Ne "
                         "correction factor, without Ne line or metadata files.")
    if mode == QUICK:
        _clean_radio_state("qpage", QUICK_STEPS)
        ss.setdefault("qpage", QUICK_STEPS[0])
        page = _clean_choice(st.radio("Step", QUICK_STEPS, key="qpage", on_change=_close_tool, index=None,
                                      format_func=lambda p: f"{p} ✓" if (done(p) if p == "Data" else "q_final" in ss)
                                      else p), QUICK_STEPS)
        page = page or ss.get("_last_qpage") or QUICK_STEPS[0]
    else:
        _clean_radio_state("page", STEPS)
        ss.setdefault("page", STEPS[0])
        page = _clean_choice(st.radio("Step", STEPS, format_func=lambda p: f"{p} ✓" if done(p) else p, key="page",
                                      on_change=_close_tool, index=None),
                             STEPS)
        page = page or ss.get("_last_page") or STEPS[0]
    st.divider()
    st.title("EOS calculations")
    st.caption("CO₂ and H₂O–CO₂ equations of state for fluid inclusions")
    ss.setdefault("eos_page", None)
    if ss.eos_page is not None and ss.eos_page not in EOS_PAGES:
        ss.eos_page = None
    st.radio("EOS calculations", list(EOS_PAGES), key="eos_page", on_change=_open_tool, args=("eos",),
             index=None, label_visibility="collapsed")
    st.divider()
    st.title("Vapour bubbles")
    st.caption("CO₂ held in melt inclusion vapour bubbles")
    ss.setdefault("bub_page", None)
    if ss.bub_page is not None and ss.bub_page not in BUB_PAGES:
        ss.bub_page = None
    st.radio("Vapour bubbles", list(BUB_PAGES), key="bub_page", on_change=_open_tool, args=("bub",),
             index=None, label_visibility="collapsed")
    st.divider()
    st.markdown("[Documentation](https://diadfit.readthedocs.io) · [GitHub](https://github.com/PennyWieser/DiadFit)")
    st.caption(f"DiadFit v{pf.__version__}. Please cite DiadFit (reference in the documentation) and the densimeter "
               "you use. Your files stay in this session only and are deleted when it ends.")

st.caption(f"DiadFit **v{pf.__version__}** · loaded from `{os.path.dirname(pf.__file__)}` · "
           f"Ne fit figures saved to disk: {'no' if NE_FIT_EXTRA else 'yes (older DiadFit, slower)'}")

if ss.get("tool") == "eos" and ss.get("eos_page"):
    page_eos(ss.eos_page)
elif ss.get("tool") == "bub" and ss.get("bub_page"):
    page_bub(ss.bub_page)
else:
    {STEPS[0]: page_data, STEPS[1]: page_neon, STEPS[2]: page_classify, STEPS[3]: page_fit,
     STEPS[4]: page_secondary, STEP_COMBINE: page_combine, QUICK: page_quick}[page]()
