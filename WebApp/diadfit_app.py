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
                                        index=list(DENSIMETERS).index("UC Berkeley (Ne lines 1117 and 1447)"),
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
    standard_comparison(final, y)
    step4_pressure_depth(final, y)

# Long-term standard comparison (bottom of step 4). The UC Berkeley FG04 record is built into the app below
# (one row per analysis: Inclusion, Date, CO2 density and its 1σ, g/cm³), so no extra file is needed.
_FG04_CSV = """\
Inclusion,Date,Density_g_cm3,Density_sigma_g_cm3
FG04_A1_1,2023-10-26,0.62854,0.00991
FG04_A1_1,2024-05-28,0.63718,0.00440
FG04_A1_1,2024-05-28,0.63180,0.00473
FG04_A1_1,2024-05-28,0.63520,0.00619
FG04_A1_1,2024-05-28,0.64280,0.00671
FG04_A1_1,2024-05-28,0.63718,0.00440
FG04_A1_1,2024-05-28,0.63180,0.00473
FG04_A1_1,2024-05-28,0.63520,0.00619
FG04_A1_1,2024-05-28,0.64280,0.00671
FG04_A1_1,2024-05-29,0.63625,0.00416
FG04_A1_1,2024-05-29,0.64183,0.00441
FG04_A1_1,2024-05-29,0.64183,0.00441
FG04_A1_1,2024-05-29,0.63625,0.00416
FG04_A1_1,2024-06-03,0.61101,0.00471
FG04_A1_1,2024-06-03,0.61719,0.00298
FG04_A1_1,2024-06-03,0.61719,0.00298
FG04_A1_1,2024-06-03,0.61101,0.00471
FG04_A1_1,2024-06-05,0.60963,0.00747
FG04_A1_1,2024-07-16,0.62033,0.00290
FG04_A1_1,2024-07-16,0.62120,0.00446
FG04_A1_1,2024-07-16,0.62033,0.00290
FG04_A1_1,2024-07-16,0.62120,0.00446
FG04_A1_1,2025-03-20,0.59816,0.00292
FG04_A1_1,2025-03-20,0.60728,0.00291
FG04_A1_1,2025-03-21,0.61301,0.00296
FG04_A1_1,2025-03-21,0.62274,0.00305
FG04_A1_1,2025-04-01,0.63046,0.00458
FG04_A1_1,2025-04-08,0.62486,0.00445
FG04_A1_1,2025-04-08,0.62290,0.00560
FG04_A1_1,2025-04-09,0.63130,0.00567
FG04_A1_1,2025-04-09,0.59881,0.00606
FG04_A1_1,2025-04-10,0.60572,0.00568
FG04_A1_1,2025-04-10,0.63409,0.00553
FG04_A1_14,2024-05-29,0.55545,0.00969
FG04_A1_14,2024-05-29,0.57847,0.00993
FG04_A1_14,2024-05-29,0.58082,0.00979
FG04_A1_14,2024-05-29,0.55545,0.00969
FG04_A1_14,2024-05-29,0.57847,0.00993
FG04_A1_14,2024-05-29,0.58082,0.00979
FG04_A1_15,2024-05-29,0.49821,0.02735
FG04_A1_15,2024-05-29,0.49821,0.02735
FG04_A1_16,2024-06-03,0.45194,0.00366
FG04_A1_16,2024-06-03,0.50044,0.00488
FG04_A1_16,2024-06-03,0.49278,0.00331
FG04_A1_16,2024-06-03,0.50044,0.00488
FG04_A1_16,2024-06-03,0.49278,0.00331
FG04_A1_16,2024-06-03,0.45194,0.00366
FG04_A1_16,2024-06-05,0.47873,0.00477
FG04_A1_16,2024-06-05,0.49415,0.00486
FG04_A1_16,2024-06-06,0.50533,0.00615
FG04_A1_16,2024-06-06,0.53123,0.00995
FG04_A1_16,2024-06-07,0.47602,0.00514
FG04_A1_16,2024-06-07,0.49578,0.00483
FG04_A1_16,2024-06-20,0.50768,0.00470
FG04_A1_16,2024-06-20,0.51318,0.00487
FG04_A1_16,2024-06-20,0.51288,0.00472
FG04_A1_16,2024-06-20,0.49796,0.00575
FG04_A1_16,2024-06-20,0.51735,0.00603
FG04_A1_16,2024-06-20,0.51255,0.00523
FG04_A1_16,2024-06-25,0.50019,0.00483
FG04_A1_16,2024-06-25,0.49126,0.00520
FG04_A1_16,2024-06-25,0.49535,0.00474
FG04_A1_16,2024-06-25,0.46610,0.00505
FG04_A1_16,2024-06-25,0.48427,0.01980
FG04_A1_16,2024-06-25,0.50855,0.00470
FG04_A1_16,2024-06-25,0.46610,0.00505
FG04_A1_16,2024-06-25,0.48427,0.01980
FG04_A1_16,2024-06-25,0.50855,0.00470
FG04_A1_16,2024-06-25,0.50019,0.00483
FG04_A1_16,2024-06-25,0.49126,0.00520
FG04_A1_16,2024-06-25,0.49535,0.00474
FG04_A1_16,2024-06-28,0.51172,0.00450
FG04_A1_16,2024-06-28,0.52390,0.00457
FG04_A1_16,2024-06-28,0.51525,0.00439
FG04_A1_16,2024-06-28,0.51306,0.00534
FG04_A1_16,2024-06-28,0.51390,0.00489
FG04_A1_16,2024-06-28,0.52432,0.00467
FG04_A1_16,2024-06-28,0.51306,0.00534
FG04_A1_16,2024-06-28,0.51390,0.00489
FG04_A1_16,2024-06-28,0.52432,0.00467
FG04_A1_16,2024-06-28,0.51172,0.00450
FG04_A1_16,2024-06-28,0.52390,0.00457
FG04_A1_16,2024-06-28,0.51525,0.00439
FG04_A1_16,2024-07-10,0.47673,0.00349
FG04_A1_2,2024-05-28,0.63646,0.00468
FG04_A1_2,2024-05-28,0.62860,0.00454
FG04_A1_2,2024-05-28,0.63511,0.00462
FG04_A1_2,2024-05-28,0.61286,0.00293
FG04_A1_2,2024-05-28,0.63646,0.00468
FG04_A1_2,2024-05-28,0.62860,0.00454
FG04_A1_2,2024-05-28,0.63511,0.00462
FG04_A1_2,2024-05-28,0.61286,0.00293
FG04_A1_2,2024-05-29,0.60594,0.00451
FG04_A1_2,2024-05-29,0.62138,0.00303
FG04_A1_2,2024-05-29,0.62138,0.00303
FG04_A1_2,2024-05-29,0.60594,0.00451
FG04_A1_2,2024-06-03,0.61958,0.00451
FG04_A1_2,2024-06-03,0.60661,0.00303
FG04_A1_2,2024-06-03,0.60661,0.00303
FG04_A1_2,2024-06-03,0.61958,0.00451
FG04_A1_2,2024-06-05,0.46489,0.00923
FG04_A1_2,2025-04-01,0.63121,0.00449
FG04_A1_2,2025-04-08,0.63652,0.00505
FG04_A1_2,2025-04-08,0.62838,0.00556
FG04_A1_2,2025-04-09,0.63116,0.00553
FG04_A1_2,2025-04-09,0.63253,0.00481
FG04_A1_2,2025-04-10,0.64428,0.00492
FG04_A1_2,2025-04-10,0.64563,0.00540
FG04_A1_4,2023-10-26,0.68300,0.00622
FG04_A1_4,2024-05-28,0.68439,0.00594
FG04_A1_4,2024-05-28,0.69205,0.00596
FG04_A1_4,2024-05-28,0.68425,0.00552
FG04_A1_4,2024-05-28,0.69774,0.00296
FG04_A1_4,2024-05-28,0.68439,0.00594
FG04_A1_4,2024-05-28,0.69205,0.00596
FG04_A1_4,2024-05-28,0.68425,0.00552
FG04_A1_4,2024-05-28,0.69774,0.00296
FG04_A1_4,2024-05-29,0.67873,0.00565
FG04_A1_4,2024-05-29,0.67953,0.00423
FG04_A1_4,2024-05-29,0.67953,0.00423
FG04_A1_4,2024-05-29,0.67873,0.00565
FG04_A1_4,2024-06-03,0.69013,0.00568
FG04_A1_4,2024-06-03,0.69727,0.00291
FG04_A1_4,2024-06-03,0.69727,0.00291
FG04_A1_4,2024-06-03,0.69013,0.00568
FG04_A1_4,2024-06-05,0.67810,0.00328
FG04_A1_4,2024-06-05,0.68716,0.00722
FG04_A1_4,2024-06-06,0.71863,0.00369
FG04_A1_4,2024-06-06,0.74177,0.00392
FG04_A1_4,2024-06-07,0.71121,0.00585
FG04_A1_4,2024-06-07,0.70453,0.00449
FG04_A1_4,2024-06-20,0.68439,0.00305
FG04_A1_4,2024-06-20,0.69004,0.00298
FG04_A1_4,2024-06-20,0.68262,0.00295
FG04_A1_4,2024-06-20,0.69142,0.00299
FG04_A1_4,2024-06-20,0.69070,0.00287
FG04_A1_4,2024-06-20,0.70343,0.00450
FG04_A1_4,2024-06-20,0.70688,0.00304
FG04_A1_4,2024-06-20,0.69070,0.00287
FG04_A1_4,2024-06-20,0.70343,0.00450
FG04_A1_4,2024-06-20,0.70688,0.00304
FG04_A1_4,2024-06-20,0.69142,0.00299
FG04_A1_4,2024-06-20,0.68439,0.00305
FG04_A1_4,2024-06-20,0.69004,0.00298
FG04_A1_4,2024-06-20,0.68262,0.00295
FG04_A1_4,2024-06-25,0.69352,0.00515
FG04_A1_4,2024-06-25,0.71006,0.00440
FG04_A1_4,2024-06-25,0.69212,0.00450
FG04_A1_4,2024-06-25,0.69034,0.00468
FG04_A1_4,2024-06-25,0.69746,0.00461
FG04_A1_4,2024-06-25,0.69055,0.00431
FG04_A1_4,2024-06-25,0.69034,0.00468
FG04_A1_4,2024-06-25,0.69746,0.00461
FG04_A1_4,2024-06-25,0.69055,0.00431
FG04_A1_4,2024-06-25,0.69352,0.00515
FG04_A1_4,2024-06-25,0.71006,0.00440
FG04_A1_4,2024-06-25,0.69212,0.00450
FG04_A1_4,2024-06-28,0.70566,0.00486
FG04_A1_4,2024-06-28,0.69173,0.00327
FG04_A1_4,2024-06-28,0.69538,0.00413
FG04_A1_4,2024-06-28,0.69197,0.00290
FG04_A1_4,2024-06-28,0.68893,0.00285
FG04_A1_4,2024-06-28,0.69353,0.00291
FG04_A1_4,2024-06-28,0.69197,0.00290
FG04_A1_4,2024-06-28,0.68893,0.00285
FG04_A1_4,2024-06-28,0.69353,0.00291
FG04_A1_4,2024-06-28,0.70566,0.00486
FG04_A1_4,2024-06-28,0.69173,0.00327
FG04_A1_4,2024-06-28,0.69538,0.00413
FG04_A1_4,2024-07-08,0.70314,0.00301
FG04_A1_4,2024-07-08,0.70241,0.00770
FG04_A1_4,2024-07-08,0.68706,0.00509
FG04_A1_4,2024-07-10,0.62181,0.00546
FG04_A1_4,2024-07-10,0.65996,0.00346
FG04_A1_4,2024-07-16,0.69558,0.00484
FG04_A1_4,2024-07-16,0.69739,0.00282
FG04_A1_4,2024-07-16,0.69371,0.00276
FG04_A1_4,2024-07-16,0.69531,0.00529
FG04_A1_4,2024-07-16,0.69654,0.00504
FG04_A1_4,2024-07-16,0.68788,0.00552
FG04_A1_4,2024-07-16,0.71079,0.00577
FG04_A1_4,2024-07-16,0.71079,0.00577
FG04_A1_4,2024-07-16,0.69531,0.00529
FG04_A1_4,2024-07-16,0.69654,0.00504
FG04_A1_4,2024-07-16,0.68788,0.00552
FG04_A1_4,2024-07-16,0.69558,0.00484
FG04_A1_4,2024-07-16,0.69739,0.00282
FG04_A1_4,2024-07-16,0.69371,0.00276
FG04_A1_4,2024-07-19,0.70776,0.00443
FG04_A1_4,2024-07-19,0.69370,0.00320
FG04_A1_4,2024-07-19,0.68402,0.00470
FG04_A1_4,2024-07-19,0.70646,0.00280
FG04_A1_4,2024-07-19,0.69290,0.00405
FG04_A1_4,2024-07-19,0.70402,0.00412
FG04_A1_4,2024-07-19,0.71040,0.00429
FG04_A1_4,2024-07-19,0.70048,0.00279
FG04_A1_4,2024-07-19,0.70649,0.00285
FG04_A1_4,2024-07-19,0.69699,0.00276
FG04_A1_4,2024-07-22,0.69589,0.00472
FG04_A1_4,2024-07-22,0.66956,0.00302
FG04_A1_4,2024-08-20,0.68666,0.00524
FG04_A1_4,2024-08-20,0.68979,0.00508
FG04_A1_4,2024-08-20,0.69318,0.00493
FG04_A1_4,2024-08-20,0.69466,0.00271
FG04_A1_4,2024-08-20,0.69605,0.00285
FG04_A1_4,2024-08-20,0.69562,0.00289
FG04_A1_4,2024-08-21,0.68924,0.00357
FG04_A1_4,2024-08-21,0.69984,0.00450
FG04_A1_4,2024-08-22,0.68801,0.00493
FG04_A1_4,2024-08-22,0.69962,0.00530
FG04_A1_4,2024-08-23,0.70292,0.00707
FG04_A1_4,2024-08-23,0.69821,0.00287
FG04_A1_4,2024-08-25,0.69606,0.00312
FG04_A1_4,2024-08-25,0.69495,0.00287
FG04_A1_4,2024-08-28,0.69225,0.00308
FG04_A1_4,2024-08-29,0.68687,0.00314
FG04_A1_4,2024-08-29,0.69143,0.00468
FG04_A1_4,2024-08-30,0.69273,0.00338
FG04_A1_4,2024-08-30,0.68511,0.00558
FG04_A1_4,2024-09-03,0.67856,0.00318
FG04_A1_4,2024-09-03,0.69394,0.00309
FG04_A1_4,2024-09-07,0.69661,0.00303
FG04_A1_4,2024-09-07,0.69076,0.00289
FG04_A1_4,2024-09-28,0.69374,0.00314
FG04_A1_4,2024-09-28,0.68935,0.00714
FG04_A1_4,2024-10-23,0.69219,0.00342
FG04_A1_4,2024-10-23,0.69703,0.00321
FG04_A1_4,2024-10-24,0.69501,0.00301
FG04_A1_4,2024-10-24,0.70121,0.00356
FG04_A1_4,2024-11-25,0.69040,0.00338
FG04_A1_4,2024-11-25,0.68499,0.00313
FG04_A1_4,2024-11-25,0.68494,0.00293
FG04_A1_4,2024-11-25,0.69888,0.00482
FG04_A1_4,2024-11-25,0.69560,0.00465
FG04_A1_4,2024-11-25,0.69854,0.00454
FG04_A1_4,2024-11-26,0.67971,0.00473
FG04_A1_4,2024-11-26,0.68332,0.00462
FG04_A1_4,2024-11-26,0.68663,0.00499
FG04_A1_4,2024-11-26,0.68267,0.00444
FG04_A1_4,2024-11-26,0.68226,0.00472
FG04_A1_4,2024-12-02,0.69281,0.00544
FG04_A1_4,2024-12-02,0.69450,0.00558
FG04_A1_4,2024-12-02,0.69471,0.00572
FG04_A1_4,2024-12-02,0.69774,0.00469
FG04_A1_4,2024-12-02,0.69297,0.00506
FG04_A1_4,2024-12-02,0.69767,0.00487
FG04_A1_4,2024-12-03,0.68545,0.00489
FG04_A1_4,2024-12-03,0.68436,0.00485
FG04_A1_4,2024-12-03,0.66644,0.00566
FG04_A1_4,2024-12-03,0.68452,0.00438
FG04_A1_4,2024-12-03,0.69378,0.00292
FG04_A1_4,2024-12-03,0.67674,0.00302
FG04_A1_4,2024-12-18,0.68657,0.00441
FG04_A1_4,2024-12-18,0.69097,0.00426
FG04_A1_4,2025-01-06,0.69123,0.00961
FG04_A1_4,2025-01-06,0.68974,0.00447
FG04_A1_4,2025-01-08,0.69127,0.00359
FG04_A1_4,2025-01-08,0.69406,0.00750
FG04_A1_4,2025-01-10,0.70122,0.00648
FG04_A1_4,2025-01-10,0.69661,0.00574
FG04_A1_4,2025-01-10,0.69156,0.00608
FG04_A1_4,2025-01-10,0.69151,0.00443
FG04_A1_4,2025-01-10,0.68289,0.00439
FG04_A1_4,2025-01-10,0.68982,0.00331
FG04_A1_4,2025-01-10,0.67949,0.00314
FG04_A1_4,2025-01-10,0.69901,0.00315
FG04_A1_4,2025-01-10,0.69393,0.00304
FG04_A1_4,2025-01-13,0.68229,0.00507
FG04_A1_4,2025-01-13,0.69945,0.00324
FG04_A1_4,2025-01-13,0.70054,0.00331
FG04_A1_4,2025-01-13,0.70710,0.00534
FG04_A1_4,2025-01-13,0.69137,0.00379
FG04_A1_4,2025-01-13,0.68271,0.00652
FG04_A1_4,2025-01-13,0.69957,0.00439
FG04_A1_4,2025-01-13,0.70082,0.00455
FG04_A1_4,2025-01-13,0.69224,0.00429
FG04_A1_4,2025-01-13,0.69031,0.00442
FG04_A1_4,2025-01-13,0.69742,0.00449
FG04_A1_4,2025-01-17,0.69216,0.00428
FG04_A1_4,2025-01-17,0.69048,0.00295
FG04_A1_4,2025-01-17,0.69316,0.00305
FG04_A1_4,2025-01-17,0.68636,0.00438
FG04_A1_4,2025-01-17,0.68686,0.00313
FG04_A1_4,2025-01-17,0.69282,0.00531
FG04_A1_4,2025-01-22,0.68506,0.00353
FG04_A1_4,2025-01-22,0.69661,0.00420
FG04_A1_4,2025-01-28,0.67936,0.00287
FG04_A1_4,2025-01-28,0.69471,0.00277
FG04_A1_4,2025-01-29,0.69530,0.00287
FG04_A1_4,2025-01-29,0.67875,0.00347
FG04_A1_4,2025-01-30,0.69631,0.00435
FG04_A1_4,2025-01-30,0.69684,0.00501
FG04_A1_4,2025-02-03,0.69802,0.00338
FG04_A1_4,2025-02-03,0.69600,0.01289
FG04_A1_4,2025-02-14,0.69736,0.00285
FG04_A1_4,2025-02-14,0.69345,0.00543
FG04_A1_4,2025-02-27,0.69754,0.00275
FG04_A1_4,2025-02-27,0.69094,0.00300
FG04_A1_4,2025-03-05,0.68772,0.00322
FG04_A1_4,2025-03-05,0.69749,0.00290
FG04_A1_4,2025-03-06,0.69272,0.00409
FG04_A1_4,2025-03-06,0.68426,0.00311
FG04_A1_4,2025-03-07,0.69112,0.00286
FG04_A1_4,2025-03-07,0.70183,0.00291
FG04_A1_4,2025-03-07,0.69405,0.00279
FG04_A1_4,2025-03-07,0.69049,0.00450
FG04_A1_4,2025-03-07,0.69399,0.00428
FG04_A1_4,2025-03-07,0.69235,0.00360
FG04_A1_4,2025-03-07,0.69112,0.00286
FG04_A1_4,2025-03-07,0.70183,0.00291
FG04_A1_4,2025-03-07,0.69405,0.00279
FG04_A1_4,2025-03-07,0.69049,0.00450
FG04_A1_4,2025-03-07,0.69399,0.00428
FG04_A1_4,2025-03-07,0.69235,0.00360
FG04_A1_4,2025-03-17,0.70110,0.00494
FG04_A1_4,2025-03-17,0.68770,0.00438
FG04_A1_4,2025-03-17,0.68752,0.00322
FG04_A1_4,2025-03-17,0.69406,0.00314
FG04_A1_4,2025-03-18,0.69363,0.00304
FG04_A1_4,2025-03-18,0.69313,0.00302
FG04_A1_4,2025-03-18,0.69451,0.00313
FG04_A1_4,2025-03-18,0.69439,0.00504
FG04_A1_4,2025-03-18,0.70216,0.00623
FG04_A1_4,2025-03-18,0.69725,0.00484
FG04_A1_4,2025-03-20,0.69698,0.00288
FG04_A1_4,2025-03-20,0.70016,0.00286
FG04_A1_4,2025-03-21,0.70062,0.00279
FG04_A1_4,2025-03-21,0.70277,0.00439
FG04_A1_4,2025-04-01,0.69301,0.00472
FG04_A1_4,2025-04-01,0.70361,0.00671
FG04_A1_4,2025-04-01,0.64718,0.00494
FG04_A1_4,2025-04-01,0.62073,0.00610
FG04_A1_4,2025-04-08,0.70255,0.00517
FG04_A1_4,2025-04-08,0.69901,0.00566
FG04_A1_4,2025-04-09,0.69508,0.00515
FG04_A1_4,2025-04-09,0.69198,0.00500
FG04_A1_4,2025-04-10,0.70947,0.00456
FG04_A1_4,2025-04-10,0.70020,0.00598
FG04_A1_4,2025-04-24,0.69606,0.00471
FG04_A1_4,2025-04-24,0.69712,0.00324
FG04_A1_4,2025-05-21,0.69084,0.00287
FG04_A1_4,2025-05-21,0.67317,0.00283
FG04_A1_4,2025-05-21,0.69098,0.00498
FG04_A1_4,2025-05-22,0.68965,0.00276
FG04_A1_4,2025-05-22,0.69218,0.00293
FG04_A1_4,2025-05-23,0.69842,0.00298
FG04_A1_4,2025-05-23,0.67865,0.19651
FG04_A1_4,2025-06-11,0.69544,0.00294
FG04_A1_4,2025-06-11,0.70203,0.00292
FG04_A1_4,2025-06-12,0.68581,0.00321
FG04_A1_4,2025-06-12,0.69149,0.00371
FG04_A1_4,2025-06-13,0.66479,0.00359
FG04_A1_4,2025-06-13,0.68415,0.00307
FG04_A1_4,2025-06-23,0.70697,0.00362
FG04_A1_4,2025-06-23,0.69978,0.00328
FG04_A1_4,2025-06-23,0.68987,0.00299
FG04_A1_4,2025-06-24,0.70475,0.00273
FG04_A1_4,2025-06-30,0.68537,0.00364
FG04_A1_4,2025-06-30,0.68526,0.00399
FG04_A1_4,2025-07-01,0.68472,0.00346
FG04_A1_4,2025-07-01,0.68700,0.00351
FG04_A1_4,2025-07-10,0.68115,0.00303
FG04_A1_4,2025-07-10,0.69400,0.00339
FG04_A1_4,2025-07-11,0.70105,0.00305
FG04_A1_4,2025-07-11,0.68561,0.00294
FG04_A1_4,2025-08-25,0.69151,0.00323
FG04_A1_4,2025-08-25,0.67520,0.00299
FG04_A1_4,2025-09-19,0.69857,0.00317
FG04_A1_4,2025-09-19,0.69491,0.00290
FG04_A1_4,2025-09-20,0.69787,0.00282
FG04_A1_4,2025-09-20,0.67942,0.00295
FG04_A1_4,2025-09-23,0.66952,0.00311
FG04_A1_4,2025-09-23,0.69759,0.00307
FG04_A1_4,2025-12-01,0.68567,0.00338
FG04_A1_4,2025-12-01,0.69981,0.00331
FG04_A1_4,2025-12-02,0.66433,0.00445
FG04_A1_4,2025-12-02,0.69277,0.00415
FG04_A1_4,2025-12-17,0.69137,0.00347
FG04_A1_4,2025-12-17,0.68543,0.00283
FG04_A1_4,2025-12-17,0.69137,0.00347
FG04_A1_4,2025-12-17,0.68543,0.00283
FG04_A1_4,2026-01-02,0.68673,0.00280
FG04_A1_4,2026-01-02,0.68866,0.00290
FG04_A1_4,2026-01-02,0.69218,0.00281
FG04_A1_4,2026-01-02,0.68673,0.00280
FG04_A1_4,2026-01-02,0.68866,0.00290
FG04_A1_4,2026-01-02,0.69218,0.00281
FG04_A1_4,2026-01-19,0.69647,0.00291
FG04_A1_4,2026-01-19,0.70208,0.00284
FG04_A1_4,2026-01-19,0.68661,0.00352
FG04_A1_4,2026-01-19,0.69215,0.00332
FG04_A1_4,2026-01-27,0.68962,0.00282
FG04_A1_4,2026-01-27,0.68450,0.00286
FG04_A1_4,2026-01-27,0.69598,0.00276
FG04_A1_4,2026-01-27,0.69031,0.00269
FG04_A1_4,2026-01-27,0.68083,0.00296
FG04_A1_4,2026-01-27,0.68839,0.00290
FG04_A1_4,2026-02-03,0.68808,0.00270
FG04_A1_4,2026-02-03,0.69205,0.00286
FG04_A1_4,2026-02-03,0.68804,0.00313
FG04_A1_4,2026-02-03,0.68992,0.00306
FG04_A1_4,2026-02-10,0.69539,0.00282
FG04_A1_4,2026-02-10,0.69455,0.00283
FG04_A1_4,2026-02-10,0.69002,0.00302
FG04_A1_4,2026-02-17,0.68874,0.00270
FG04_A1_4,2026-02-17,0.69603,0.00284
FG04_A1_4,2026-02-17,0.69759,0.00273
FG04_A1_4,2026-02-17,0.68709,0.00292
FG04_A1_4,2026-02-17,0.69495,0.00292
FG04_A1_4,2026-03-03,0.68341,0.00291
FG04_A1_4,2026-03-03,0.69314,0.00285
FG04_A1_4,2026-05-08,0.69088,0.00316
FG04_A1_4,2026-05-08,0.67762,0.00311
FG04_A1_4,2026-05-08,0.68901,0.00331
FG04_A1_4,2026-07-27,0.69251,0.00312
FG04_A1_4,2026-07-27,0.69599,0.00331
FG04_A1_4,2026-07-27,0.68529,0.00375
"""


def _norm_name(s):
    """Lower-case, letters and digits only, 'FGO4' read as 'FG04'."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower()).replace("fgo4", "fg04")


def _match_inclusion(fname, names):
    """Reference inclusion named in a spectrum name, ignoring case and separators ('FG04-A1-4_start' -> 'FG04_A1_4').
    The name must not run on into more digits, so 'FG04_A1_16' never counts as 'FG04_A1_1'."""
    f = str(fname).lower().replace("fgo4", "fg04")
    hits = []
    for n in names:
        tokens = re.findall(r"[a-z0-9]+", str(n).lower().replace("fgo4", "fg04"))
        if tokens and re.search(r"(?<![a-z0-9])" + r"[\s_\-]*".join(tokens) + r"(?![0-9])", f):
            hits.append(n)
    return max(hits, key=lambda n: len(str(n))) if hits else None


@st.cache_data(show_spinner=False)
def _load_std_ref():
    ref = pd.read_csv(io.StringIO(_FG04_CSV), parse_dates=["Date"])
    return ref.assign(Filename=ref["Inclusion"])


def _robust_stats(x):
    """Median and a robust 1σ (1.4826 x median absolute deviation), so a few bad analyses don't widen the band."""
    x = pd.to_numeric(x, errors="coerce").dropna()
    med = float(x.median())
    sd = 1.4826 * float((x - med).abs().median())
    if not sd > 0:
        sd = float(x.std()) if len(x) > 1 else 0.0
    return med, sd, len(x)


def _session_day(final):
    if "date" in final and len(final):
        d = pd.to_datetime(str(final["date"].iloc[0]).strip(), errors="coerce")
        if pd.notna(d):
            return d.normalize()
    return pd.Timestamp.today().normalize()


def _std_reference():
    """The long-term record as a table (Inclusion, Date, Density_g_cm3, Density_sigma_g_cm3, Filename),
    from the bundled UC Berkeley FG04 file or an uploaded spreadsheet. None if nothing to compare with yet."""
    src = st.radio("Long-term record", ["UC Berkeley FG04 record", "Upload your own record"],
                   horizontal=True, key="std_src")
    if src.startswith("UC"):
        ref = _load_std_ref()
        st.caption(f"{len(ref)} analyses of FG04 inclusions, {ref['Date'].min():%b %Y} to {ref['Date'].max():%b %Y}, "
                   "measured on the UC Berkeley WITec and converted with the UC Berkeley densimeter. "
                   "Only compare data from that instrument and densimeter.")
        return ref
    up = st.file_uploader("Your long-term record (.xlsx or .csv)", type=["xlsx", "xls", "csv"], key="std_up",
                          help="One row per analysis of your standard: a date, a density (g/cm³), and optionally "
                               "its 1σ and the name of the standard or inclusion.")
    if up is None:
        return None
    try:
        if up.name.lower().endswith(".csv"):
            raw = pd.read_csv(up)
        else:
            sheets = pd.ExcelFile(up).sheet_names
            sheet = st.selectbox("Sheet", sheets, key="std_sheet") if len(sheets) > 1 else sheets[0]
            raw = pd.read_excel(up, sheet_name=sheet)
    except Exception as e:
        st.error(f"Could not read {up.name}: {type(e).__name__}: {e}")
        return None
    a, b, c, d = st.columns(4)
    with a:
        dcol = col_pick(raw, "Date", ["date", "day"], "std_dcol", numeric=False)
    with b:
        rcol = col_pick(raw, "Density (g/cm³)", ["density g/cm3", "density_g_cm3", "density"], "std_rcol")
    with c:
        ecol = col_pick(raw, "1σ (optional)", ["σ density", "density_sigma", "sigma", "err"], "std_ecol",
                        optional=True)
    with d:
        ncol = col_pick(raw, "Standard / inclusion name (optional)",
                        ["standard_name", "inclusion", "standard", "name", "sample"], "std_ncol",
                        optional=True, numeric=False)
    ref = pd.DataFrame({
        "Inclusion": raw[ncol].astype(str).str.strip() if ncol is not None else "Standard",
        "Date": pd.to_datetime(raw[dcol].astype(str).str.strip(), errors="coerce", format="mixed"),
        "Density_g_cm3": pd.to_numeric(raw[rcol], errors="coerce"),
        "Density_sigma_g_cm3": pd.to_numeric(raw[ecol], errors="coerce") if ecol is not None else np.nan,
        "Filename": raw[ncol].astype(str) if ncol is not None else "",
    }).dropna(subset=["Date", "Density_g_cm3"]).reset_index(drop=True)
    if ref.empty:
        st.error("No rows with both a readable date and a density.")
        return None
    st.caption(f"{len(ref)} analyses read, {ref['Date'].min():%b %Y} to {ref['Date'].max():%b %Y}.")
    return ref


def standard_comparison(final, y):
    """Plot today's analyses of a standard against its long-term record."""
    st.subheader("Compare with the long-term standard")
    if y != "Density g/cm3":
        st.info("Choose a densimeter above to compare with the long-term record, which is stored as density.")
        return
    ref = _std_reference()
    if ref is None:
        return

    c1, c2 = st.columns([2, 1])
    with c1:
        text = st.text_input("This session's spectra of the standard have names containing", "FG04", key="std_text",
                             help="Case-insensitive; 'FGO4' also matches 'FG04'.")
    t = _norm_name(text)
    sess = final[[bool(t) and t in _norm_name(f) for f in final["filename"]]].copy()
    names = sorted(ref["Inclusion"].unique(), key=lambda n: -int((ref["Inclusion"] == n).sum()))
    sess["Inclusion"] = [_match_inclusion(f, names) for f in sess["filename"]]
    found = sess["Inclusion"].dropna()
    default = found.mode().iloc[0] if len(found) else names[0]
    with c2:
        inc = st.selectbox("Inclusion", names, index=names.index(default), key="std_inc",
                           format_func=lambda n: f"{n} ({int((ref['Inclusion'] == n).sum())} analyses)")
    use_all = st.checkbox("Use every matching spectrum, even if its name doesn't say which inclusion", key="std_all",
                          value=False, help="For files named e.g. 'FG04_start' with no inclusion number.")
    today = sess if use_all else sess[sess["Inclusion"] == inc]

    r = ref[ref["Inclusion"] == inc].copy()
    med, sd, n = _robust_stats(r["Density_g_cm3"])
    day = _session_day(final)

    m1, m2, m3 = st.columns(3)
    m1.metric("Long-term median (g/cm³)", f"{med:.4f}", help=f"n = {n}; robust 1σ = {sd:.4f}")
    if len(today):
        mean = float(today["Density g/cm3"].mean())
        z = (mean - med) / sd if sd > 0 else np.nan
        m2.metric(f"This session, mean of {len(today)} (g/cm³)", f"{mean:.4f}",
                  f"{mean - med:+.4f} ({100 * (mean - med) / med:+.1f}%)", delta_color="off")
        m3.metric("Offset in long-term σ", f"{z:+.1f}σ" if np.isfinite(z) else "n/a")
        if np.isfinite(z) and abs(z) > 2:
            st.warning(f"This session's {inc} is {abs(z):.1f}σ from its long-term value. Check the Ne correction "
                       "and the standard's fits before trusting today's densities.")
    else:
        st.info(f"No spectra in this session match '{text}' and {inc}; showing the long-term record only.")

    ref_pts = r.assign(Source="Long-term record", lo=r["Density_g_cm3"] - r["Density_sigma_g_cm3"],
                       hi=r["Density_g_cm3"] + r["Density_sigma_g_cm3"])
    sess_pts = pd.DataFrame({"Date": day, "Density_g_cm3": today["Density g/cm3"].to_numpy(),
                             "Density_sigma_g_cm3": today["σ Density g/cm3"].to_numpy() if "σ Density g/cm3" in today else np.nan,
                             "Filename": today["filename"].to_numpy(), "Source": "This session"})
    sess_pts = sess_pts.assign(lo=sess_pts["Density_g_cm3"] - sess_pts["Density_sigma_g_cm3"],
                               hi=sess_pts["Density_g_cm3"] + sess_pts["Density_sigma_g_cm3"])
    pts = pd.concat([ref_pts, sess_pts], ignore_index=True)
    x0, x1 = pts["Date"].min() - pd.Timedelta(days=15), pts["Date"].max() + pd.Timedelta(days=15)
    band = pd.DataFrame({"x": [x0, x0], "x2": [x1, x1], "lo": [med - 2 * sd, med - sd], "hi": [med + 2 * sd, med + sd],
                         "Band": ["±2σ", "±1σ"]})

    # y range: fit the data and its error bars, but never wider than the long-term median ± 0.1 g/cm³.
    # Points or bars beyond that are clipped (hidden) at the edge of the plot.
    lo_all = np.nanmin(np.r_[pts["lo"].to_numpy(dtype=float), pts["Density_g_cm3"].to_numpy(dtype=float), med - 2 * sd])
    hi_all = np.nanmax(np.r_[pts["hi"].to_numpy(dtype=float), pts["Density_g_cm3"].to_numpy(dtype=float), med + 2 * sd])
    pad = 0.05 * max(hi_all - lo_all, 0.002)
    ydom = [max(lo_all - pad, med - 0.1), min(hi_all + pad, med + 0.1)]
    yscale = alt.Scale(domain=ydom, zero=False)
    n_out = int(((pts["Density_g_cm3"] < med - 0.1) | (pts["Density_g_cm3"] > med + 0.1)).sum())

    colours = alt.Scale(domain=["Long-term record", "This session"], range=["#8a8a8a", "#e8590c"])
    x = alt.X("Date:T", title="Date")  # the shaded bands span x0..x1, which sets the axis range
    bands = alt.Chart(band).mark_rect(color="#257de0", clip=True).encode(
        x="x:T", x2="x2:T", y=alt.Y("lo:Q", scale=yscale), y2="hi:Q",
        opacity=alt.Opacity("Band:N", scale=alt.Scale(domain=["±2σ", "±1σ"], range=[0.08, 0.16]), legend=None))
    median = alt.Chart(pd.DataFrame({"y": [med]})).mark_rule(color="#257de0", strokeDash=[6, 4]).encode(
        y=alt.Y("y:Q", scale=yscale))
    err = pts.dropna(subset=["lo"])
    bars = alt.Chart(err).mark_rule(strokeWidth=1.5, opacity=0.8, clip=True).encode(
        x=x, y=alt.Y("lo:Q", scale=yscale), y2="hi:Q", color=alt.Color("Source:N", scale=colours, legend=None))
    caps = (alt.Chart(err).mark_tick(thickness=1.5, size=8, opacity=0.8, clip=True)
            .encode(x=x, color=alt.Color("Source:N", scale=colours, legend=None)))
    caps = caps.encode(y=alt.Y("lo:Q", scale=yscale)) + caps.encode(y=alt.Y("hi:Q", scale=yscale))
    dots = alt.Chart(pts).mark_point(filled=True, clip=True).encode(
        x=x, y=alt.Y("Density_g_cm3:Q", title="CO₂ density (g/cm³)", scale=yscale),
        color=alt.Color("Source:N", scale=colours, title=None, legend=alt.Legend(orient="top")),
        size=alt.condition(alt.datum.Source == "This session", alt.value(90), alt.value(30)),
        tooltip=["Filename:N", alt.Tooltip("Date:T", format="%Y-%m-%d"),
                 alt.Tooltip("Density_g_cm3:Q", title="Density", format=".4f"),
                 alt.Tooltip("Density_sigma_g_cm3:Q", title="1σ", format=".4f")])
    st.altair_chart((bands + median + bars + caps + dots).properties(height=340).interactive(bind_y=False),
                    width="stretch")
    if n_out:
        st.caption(f"{n_out} analyses lie more than 0.1 g/cm³ from the median and are off the plot.")
    st.caption(f"Dashed line: long-term median of {inc}. Shading: ±1σ and ±2σ, where σ is a robust spread "
               "(1.4826 × median absolute deviation), so a few outliers don't widen it. Error bars: 1σ of each analysis.")



def _names_matching(names, include, exclude):
    """Case-insensitive select_names: names containing any comma-separated include string (all if none given)
    and none of the excludes."""
    inc = [t.strip().lower() for t in include.split(",") if t.strip()]
    exc = [t.strip().lower() for t in exclude.split(",") if t.strip()]
    return [n for n in names
            if (not inc or any(t in str(n).lower() for t in inc)) and not any(t in str(n).lower() for t in exc)]


def _pressure_kbar(rho, t_k, eos, xh, t_amb_k, hloss):
    """Entrapment pressure (kbar) for each density: pure CO2 (SW96 / SP94), or H2O-CO2 (DZ06) when xh > 0."""
    rho = pd.Series(np.clip(np.asarray(rho, float), 1e-4, None))
    if eos == DZ06:
        p, _ = dz06_pressure(tuple(rho), tuple([t_k] * len(rho)), tuple([xh] * len(rho)), t_amb_k, hloss)
        return np.asarray(p, float)
    P, _, _ = call(pf.calculate_P_for_rho_T, CO2_dens_gcm3=rho, T_K=pd.Series([t_k] * len(rho), dtype=float), EOS=eos)
    return np.asarray(P["P_kbar"], float)


def step4_pressure_depth(final, y):
    """Simple EOS calculation on this session's densities: one temperature and one XH2O for the selected
    spectra (e.g. the fluid inclusions or the melt inclusion bubbles), then depth from a crustal density model."""
    st.subheader("Pressure and depth")
    if y != "Density g/cm3":
        st.info("Choose a densimeter above to calculate pressures and depths from the CO₂ densities.")
        return
    if not st.toggle("Calculate entrapment pressures and depths", key="s4p_on"):
        st.caption("One temperature and XH₂O for a set of spectra. The EOS tools in the sidebar do more "
                   "(a temperature per inclusion, Monte Carlo uncertainties).")
        return

    left, right = st.columns([1, 1.5], gap="large")
    with left:
        a, b = st.columns(2)
        include = a.text_input("Names contain", "FI", key="s4p_inc",
                               help="Comma-separated, any case, e.g. 'FI' for fluid inclusions or 'MI' for melt "
                                    "inclusion bubbles. Leave empty for all spectra.")
        exclude = b.text_input("…and don't contain", "FG04, Ne", key="s4p_exc",
                               help="Comma-separated, e.g. the standard's name.")
        names = _names_matching(list(final["filename"]), include, exclude)
        sel = final[final["filename"].isin(names)].reset_index(drop=True)
        sel = sel[pd.to_numeric(sel["Density g/cm3"], errors="coerce").notna()].reset_index(drop=True)
        st.caption(f"{len(sel)} of {len(final)} spectra selected.")
        if not len(sel):
            right.info("No spectra match. Change the name filter.")
            return
        with st.expander(f"Selected spectra ({len(sel)})"):
            st.dataframe(sel[["filename", "Density g/cm3"]], hide_index=True)

        t_c = st.number_input("Entrapment temperature (°C)", value=1150.0, step=10.0, key="s4p_t")
        xh = st.number_input("XH₂O (molar, in the fluid when trapped)", value=0.0, min_value=0.0, max_value=0.99,
                             step=0.01, format="%.2f", key="s4p_xh",
                             help="0 = pure CO₂. Above 0, the H₂O–CO₂ EOS of Duan & Zhang (2006) is used.")
        hloss, t_amb = True, 37.0
        if xh > 0:
            if not _has_coolprop():
                st.warning(f"{DZ06_NAME} needs the CoolProp package (`conda install -c conda-forge coolprop`, then "
                           "restart the app). Set XH₂O to 0 to use a pure-CO₂ EOS.")
                return
            eos = DZ06
            st.caption(f"EOS: {DZ06_NAME}.")
            c, d = st.columns([1.4, 1])
            hloss = c.radio("The H₂O was", ["Lost from the inclusion", "Kept (as a film)"], key="s4p_hloss",
                            help="Lost: the measured CO₂ density is all that is left, so the bulk density is "
                                 "recalculated with the H₂O added back. Kept: H₂O is still in the inclusion as a "
                                 "film on the walls.") == "Lost from the inclusion"
            t_amb = d.number_input("Room temperature (°C)", value=37.0, step=1.0, key="s4p_amb",
                                   help="Temperature at which the CO₂ density was measured.")
        else:
            eos = eos_choice("s4p_eos")
        crust, c_desc = crust_input("s4p_c")

    rho = pd.to_numeric(sel["Density g/cm3"], errors="coerce").to_numpy()
    sig = (pd.to_numeric(sel["σ Density g/cm3"], errors="coerce").fillna(0).to_numpy()
           if "σ Density g/cm3" in sel else np.zeros(len(sel)))
    t_k, t_amb_k = t_c + 273.15, t_amb + 273.15
    try:
        with right, st.spinner("Calculating pressures" + (" (the H₂O–CO₂ EOS is slow)..." if eos == DZ06 else "...")):
            p = _pressure_kbar(rho, t_k, eos, xh, t_amb_k, hloss)
            p_lo = _pressure_kbar(rho - sig, t_k, eos, xh, t_amb_k, hloss)
            p_hi = _pressure_kbar(rho + sig, t_k, eos, xh, t_amb_k, hloss)
            dep, _, _ = call(pf.convert_pressure_to_depth, P_kbar=pd.Series(p), **crust)
            d_lo, _, _ = call(pf.convert_pressure_to_depth, P_kbar=pd.Series(p_lo), **crust)
            d_hi, _, _ = call(pf.convert_pressure_to_depth, P_kbar=pd.Series(p_hi), **crust)
    except Exception as e:
        right.error(f"Calculation failed: {type(e).__name__}: {e}")
        return

    out = pd.DataFrame({
        "Spectrum #": np.arange(1, len(sel) + 1), "filename": sel["filename"],
        "CO2_dens_gcm3": rho, "σ CO2_dens_gcm3": sig, "T_C": t_c, "XH2O": xh,
        "P_kbar": p, "σ P_kbar": np.abs(p_hi - p_lo) / 2, "P_MPa": 100 * p, "σ P_MPa": 50 * np.abs(p_hi - p_lo),
        "Depth_km": np.asarray(dep, float),
        "σ Depth_km": np.abs(np.asarray(d_hi, float) - np.asarray(d_lo, float)) / 2,
    })
    labels = {"CO2_dens_gcm3": "CO₂ density (g/cm³)", "Spectrum #": "Spectrum (run order)",
              "Depth_km": "Depth (km)", "P_kbar": "Pressure (kbar)", "P_MPa": "Pressure (MPa)"}
    with right:
        m1, m2, m3 = st.columns(3)
        m1.metric("Inclusions", len(out))
        m2.metric("Median pressure", f"{np.nanmedian(out['P_kbar']):.2f} kbar ({np.nanmedian(out['P_MPa']):.0f} MPa)")
        m3.metric("Median depth", f"{np.nanmedian(out['Depth_km']):.1f} km" if out["Depth_km"].notna().any() else "–")
        a, b = st.columns(2)
        xc = a.selectbox("x axis", ["CO2_dens_gcm3", "Spectrum #"], key="s4p_x", format_func=labels.get)
        yc = b.selectbox("y axis", ["Depth_km", "P_kbar", "P_MPa"], key="s4p_y", format_func=labels.get)
        eos_chart(out, xc, yc, yerr=f"σ {yc}", reverse_y=True, xtitle=labels[xc], ytitle=labels[yc],
                  tooltip=["filename", alt.Tooltip("CO2_dens_gcm3:Q", title="Density", format=".4f"),
                           alt.Tooltip("P_kbar:Q", format=".3f"), alt.Tooltip("Depth_km:Q", format=".2f")])
        if out["Depth_km"].isna().any():
            st.caption(f"{int(out['Depth_km'].isna().sum())} pressures are outside the range of the crustal "
                       "density model, so they have no depth.")
        eos_desc = (f"{DZ06_NAME}, XH₂O {xh:g}, H₂O {'lost' if hloss else 'kept'}" if eos == DZ06 else EOS_NAMES[eos])
        st.caption(f"{eos_desc}; {t_c:g} °C; crust: {c_desc}. Error bars: from the 1σ density uncertainty only "
                   "(temperature, XH₂O and the crustal model are taken as exact).")
        st.dataframe(out, hide_index=True)
        tag = _safe_name(include) if include.strip() else "all"
        st.download_button("Download pressures and depths (Excel)", to_excel({"Pressure_depth": out}),
                           file_name=f"Pressure_depth_{tag}.xlsx", key="s4p_dl")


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
                "then depth from a crustal density model. Optionally, propagate the uncertainties in temperature, "
                "density, crustal density and XH₂O by Monte Carlo simulation (Examples 5c and 5e).")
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

        mc = st.toggle("Propagate uncertainties (Monte Carlo)", key="e1_mc",
                       help="Each inclusion is simulated N times with its inputs drawn from their uncertainties; "
                            "the spread of the results gives the 1σ on pressure and depth.")
        go = False
        if mc and crust.get("model") == "four-step":
            st.warning("The four-step crustal model can't be used in the Monte Carlo simulation. Choose another model.")
            mc = False
        if mc:
            st.markdown("**Uncertainties (1σ)**")
            tcol_guess = _guess([c for c in df.columns if c != dcol], ["σ t", "σt", "t_err", "err_t", "sigma_t",
                                                                       "temp_err", "t_sigma", "σ temp"])
            how_t = st.radio("Temperature uncertainty", ["From a column", "One value"], index=0 if tcol_guess else 1,
                             horizontal=True, key=f"e1_eT_how_{sig}",
                             help="From a column: each inclusion's own 1σ on its entrapment temperature.")
            if how_t == "From a column":
                a, b, c = st.columns([1.6, 1, 1])
                with a:
                    tecol = col_pick(df.drop(columns=[dcol]), "Temperature 1σ column",
                                     ["σ t", "t_err", "err_t", "sigma_t", "temp_err", "σ temp", "err", "σ"],
                                     f"e1_eTc_{sig}")
                eT_t = b.selectbox("As", ["Abs", "Perc"], format_func={"Abs": "K (= °C)", "Perc": "%"}.get,
                                   key=f"e1_eTt_{sig}")
                eT_d = c.selectbox("Distribution", ["normal", "uniform"], key="e1_eTd")
                eT, eT_desc = (num_col(df, tecol).fillna(0.0), eT_t, eT_d), f"T 1σ from column {tecol}"
            else:
                eT = _err_input("temperature", "e1_eT", 50, "K")
                eT_desc = f"T ±{eT[0]:g} {'%' if eT[1] == 'Perc' else 'K'}"
            ecol_guess = _guess([c for c in df.columns if c != dcol], ["σ dens", "σ", "sigma", "err", "unc", "std"])
            how_d = st.radio("CO₂ density uncertainty", ["From a column", "One value"], index=0 if ecol_guess else 1,
                             horizontal=True, key=f"e1_eD_how_{sig}",
                             help="From a column: each inclusion's own 1σ, e.g. 'σ Density g/cm3' from step 4.")
            if how_d == "From a column":
                a, b, c = st.columns([1.6, 1, 1])
                with a:
                    ecol = col_pick(df.drop(columns=[dcol]), "Density 1σ column",
                                    ["σ dens", "σ", "sigma", "err", "unc", "std"], f"e1_eDc_{sig}")
                eD_t = b.selectbox("As", ["Abs", "Perc"], format_func={"Abs": "g/cm³", "Perc": "%"}.get,
                                   key=f"e1_eDt_{sig}")
                eD_d = c.selectbox("Distribution", ["normal", "uniform"], key="e1_eDd")
                eD, eD_desc = (num_col(df, ecol).fillna(0.0), eD_t, eD_d), f"density 1σ from column {ecol}"
            else:
                eD = _err_input("CO₂ density", "e1_eD", 0.002925, "g/cm³")
                eD_desc = f"density ±{eD[0]:g} {'%' if eD[1] == 'Perc' else 'g/cm³'}"
            eC = (0.0, "Abs", "normal")
            if "crust_dens_kgm3" in crust:
                eC = _err_input("crustal density", "e1_eC", 0, "kg/m³")
            eX = _err_input("XH₂O", "e1_eX", 0.05, "abs.") if eos == DZ06 else None
            n_dup = int(st.number_input("Simulations per inclusion", value=1000, min_value=50, max_value=20000,
                                        step=100, key="e1_n"))
            n_calc = len(df) * n_dup
            if eos == DZ06 and n_calc > 20000:
                st.warning(f"That is up to {n_calc:,} mixed-fluid calculations, which can take many minutes. "
                           "Try fewer simulations first.")
            go = st.button(f"Run the simulations ({n_calc:,})", type="primary", key="e1_go")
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

    mc_note = None
    if mc:
        ok_np = ok.to_numpy()
        e_d = eD[0][ok_np].reset_index(drop=True) if isinstance(eD[0], pd.Series) else eD[0]
        e_t = eT[0][ok_np].reset_index(drop=True) if isinstance(eT[0], pd.Series) else eT[0]
        x_ok = xh[ok].reset_index(drop=True) if xh is not None else None
        mc_key = (tuple(out["Sample"]), tuple(np.round(out["CO2_dens_gcm3"], 6)), tuple(np.round(t_k[ok], 3)),
                  tuple(np.round(e_d, 6)) if isinstance(e_d, pd.Series) else e_d, eD[1:],
                  tuple(np.round(e_t, 4)) if isinstance(e_t, pd.Series) else e_t, eT[1:], eC, eX, eos,
                  tuple(x_ok) if x_ok is not None else None, str(crust), n_dup)
        if go:
            with right:
                bar = st.progress(0.0, text="Running the simulations...")
                avs = []
                try:
                    for i in range(len(out)):
                        kw = dict(sample_ID=pd.Series([out["Sample"].iloc[i]]),
                                  CO2_dens_gcm3=pd.Series([out["CO2_dens_gcm3"].iloc[i]]),
                                  T_K=pd.Series([float(t_k[ok].iloc[i])]), multiprocess=False,
                                  EOS="SW96" if eos == DZ06 else eos, N_dup=n_dup, plot_figure=False, fig_i=0,
                                  error_T_K=float(e_t.iloc[i]) if isinstance(e_t, pd.Series) else e_t,
                                  error_type_T_K=eT[1], error_dist_T_K=eT[2],
                                  error_CO2_dens=float(e_d.iloc[i]) if isinstance(e_d, pd.Series) else e_d,
                                  error_type_CO2_dens=eD[1], error_dist_CO2_dens=eD[2],
                                  error_crust_dens=eC[0], error_type_crust_dens=eC[1], error_dist_crust_dens=eC[2],
                                  **crust)
                        if eos == DZ06:
                            kw.update(XH2O=pd.Series([float(x_ok.iloc[i])]), error_XH2O=eX[0],
                                      error_type_XH2O=eX[1], error_dist_XH2O=eX[2])
                        (av_i, _, _), _, _ = call(pf.propagate_FI_uncertainty, _figs=False, **kw)
                        avs.append(av_i)
                        bar.progress((i + 1) / len(out), text=f"Simulated {i + 1} of {len(out)} inclusions")
                except Exception as e:
                    bar.empty()
                    st.error(f"Simulation failed: {type(e).__name__}: {e}")
                    return
                bar.empty()
            ss.e1_mc_res = (mc_key, pd.concat(avs, ignore_index=True))
        if ss.get("e1_mc_res") is not None and ss.e1_mc_res[0] == mc_key:
            av = ss.e1_mc_res[1]
            pe = next((c for c in ("std_dev_MC_P_kbar_from_percentile", "std_dev_MC_P_kbar") if c in av), None)
            de = next((c for c in ("std_dev_MC_D_km_from_percentile", "std_dev_MC_D_km") if c in av), None)
            if pe is not None:
                out.insert(out.columns.get_loc("P_kbar") + 1, "σ P_kbar", np.asarray(av[pe], float))
                out.insert(out.columns.get_loc("P_MPa") + 1, "σ P_MPa", 100 * np.asarray(av[pe], float))
            if de is not None:
                out.insert(out.columns.get_loc("Depth_km") + 1, "σ Depth_km", np.asarray(av[de], float))
            mc_note = (f"Monte Carlo 1σ from {n_dup:,} simulations per inclusion: {eT_desc}, {eD_desc}"
                       + (f", crustal density ±{eC[0]:g}" if eC[0] else "")
                       + (f", XH₂O ±{eX[0]:g} (H₂O assumed lost)" if eX else "") + ".")
        else:
            right.info("Set the uncertainties, then press **Run the simulations**. The values below have no "
                       "uncertainties yet." if "e1_mc_res" not in ss else
                       "The inputs have changed since the last simulation. Run the simulations again.")
    with right:
        st.subheader("Results")
        if len(out) == 1:
            m1, m2, m3 = st.columns(3)
            pm = lambda c, f: (f" ± {out[c].iloc[0]:{f}}" if c in out and np.isfinite(out[c].iloc[0]) else "")
            m1.metric("Pressure", f"{out['P_kbar'].iloc[0]:.3f}{pm('σ P_kbar', '.3f')} kbar")
            m2.metric("Pressure", f"{out['P_MPa'].iloc[0]:.1f}{pm('σ P_MPa', '.1f')} MPa")
            m3.metric("Depth", f"{out['Depth_km'].iloc[0]:.2f}{pm('σ Depth_km', '.2f')} km"
                      if np.isfinite(out['Depth_km'].iloc[0]) else "–")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Inclusions", len(out))
            m2.metric("Median pressure", f"{out['P_kbar'].median():.2f} kbar")
            m3.metric("Median depth", f"{out['Depth_km'].median():.1f} km")
            num = [c for c in out.columns if c not in ("Sample",) and not str(c).startswith("σ ")
                   and pd.to_numeric(out[c], errors="coerce").notna().any()]
            a, b, c = st.columns(3)
            xc = a.selectbox("x axis", num, index=0, key="e1_x")
            yc = b.selectbox("y axis", ["Depth_km", "P_kbar", "P_MPa"], key="e1_y")
            cc = c.selectbox("Colour by", [None] + [x for x in out.columns if x.startswith("in: ")], key="e1_col",
                             format_func=lambda v: "(none)" if v is None else v)
            plot = out.assign(**{xc: pd.to_numeric(out[xc], errors="coerce")})
            yerr = f"σ {yc}" if f"σ {yc}" in plot else None
            eos_chart(plot, xc, yc, yerr=yerr, color=cc, reverse_y=True, ytitle=f"{yc} ± 1σ" if yerr else None,
                      tooltip=["Sample", alt.Tooltip("CO2_dens_gcm3:Q", format=".4f"),
                               alt.Tooltip("P_kbar:Q", format=".3f"), alt.Tooltip("Depth_km:Q", format=".2f")]
                      + ([alt.Tooltip(f"{yerr}:Q", format=".3f")] if yerr else []))
        if out["Depth_km"].isna().any():
            st.caption(f"{int(out['Depth_km'].isna().sum())} pressures are outside the range of the crustal "
                       "density model, so they have no depth.")
        eos_desc = (f"{DZ06_NAME}, {x_desc}, H₂O {'lost' if hloss else 'kept'}" if eos == DZ06 else EOS_NAMES[eos])
        st.caption(f"{eos_desc}; temperature: {t_desc}; crust: {c_desc}." + (f" {mc_note}" if mc_note else ""))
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
                "homogenisation temperature (with its Monte Carlo uncertainty if you want it), and the densities of "
                "coexisting liquid and vapour.")
    if not _has_coolprop():
        st.warning("These calculations need the CoolProp package (`conda install -c conda-forge coolprop`, then "
                   "restart the app).")
        return
    t1, t3 = st.tabs(["Density from homogenisation",
                      "Visualizing densities of co-existing liquid and vapor phases"])
    with t1:
        _eos_microthermometry_t1()
    with t3:
        _eos_microthermometry_t3()


@st.cache_data(show_spinner=False, max_entries=512)
def _homog_mc(th, hto, err, dist, n):
    """Monte Carlo on one homogenisation temperature: 1σ of the liquid, gas and bulk densities, and the draws."""
    (_, allr), _, _ = call(pf.propagate_microthermometry_uncertainty, _figs=False, T_h_C=float(th), Sample_ID="FI",
                           error_T_h_C=float(err), N_dup=int(n), EOS="SW96", homog_to=hto,
                           error_dist_T_h_C=dist, error_type_T_h_C="Abs")
    liq = pd.to_numeric(allr["Liq_gcm3"], errors="coerce")
    gas = pd.to_numeric(allr["Gas_gcm3"], errors="coerce")
    bulk = liq if hto == "L" else gas
    return float(liq.std()), float(gas.std()), float(bulk.std()), allr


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
        mc = st.toggle("Propagate the uncertainty in T_h (Monte Carlo)", key="e3_mc",
                       help="Each homogenisation temperature is simulated N times within its uncertainty; the spread "
                            "of the resulting densities gives their 1σ.")
        if mc:
            ecol_guess = _guess([c for c in df.columns if c != tcol], ["σ", "err", "sigma", "unc", "±"])
            how_e = st.radio("T_h uncertainty (1σ)", ["One value", "From a column"], index=1 if ecol_guess else 0,
                             horizontal=True, key=f"e3_eh_{sig}")
            a, b, c = st.columns(3)
            if how_e == "From a column":
                with a:
                    ecol = col_pick(df.drop(columns=[tcol]), "± column (°C)", ["σ", "err", "sigma", "unc", "±"],
                                    f"e3_ec_{sig}")
                e_th, e_desc = num_col(df, ecol).fillna(0.0), f"T_h 1σ from column {ecol}"
            else:
                e1 = a.number_input("± (°C)", value=0.3, min_value=0.0, step=0.1, key="e3_e",
                                    help="E.g. the stage calibration, or how sure you are when the bubble vanished.")
                e_th, e_desc = pd.Series(e1, index=range(len(df)), dtype=float), f"T_h ±{e1:g} °C"
            dist = b.selectbox("Distribution", ["normal", "uniform"], key="e3_d")
            n_mc = int(c.number_input("Simulations", value=1000, min_value=100, max_value=20000, step=100,
                                      key="e3_n"))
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
        draws = {}
        if res is not None and mc:
            e_ok = e_th[ok].reset_index(drop=True)
            sd = {"σ Bulk_gcm3": [], "σ Liq_gcm3": [], "σ Gas_gcm3": []}
            try:
                with right, st.spinner(f"Simulating {len(res)} × {n_mc:,} homogenisation temperatures..."):
                    for i in range(len(res)):
                        s_l, s_g, s_b, allr = _homog_mc(float(th[ok].iloc[i]), str(hom.iloc[i]), float(e_ok.iloc[i]),
                                                        dist, n_mc)
                        sd["σ Liq_gcm3"].append(s_l)
                        sd["σ Gas_gcm3"].append(s_g)
                        sd["σ Bulk_gcm3"].append(s_b)
                        draws[str(res["Sample_ID"].iloc[i]) if "Sample_ID" in res else str(i + 1)] = allr
            except Exception as e:
                right.error(f"Simulation failed: {type(e).__name__}: {e}")
                sd = None
            if sd is not None:
                res = res.copy()
                for col_, vals in sd.items():
                    base_ = col_[2:]
                    pos = res.columns.get_loc(base_) + 1 if base_ in res else len(res.columns)
                    res.insert(pos, col_, vals)
        if res is not None:
            with right:
                pm = lambda c: (f" ± {res[c].iloc[0]:.4f}" if c in res and np.isfinite(res[c].iloc[0]) else "")
                if len(res) == 1:
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Bulk density", f"{res['Bulk_gcm3'].iloc[0]:.4f}{pm('σ Bulk_gcm3')} g/cm³")
                    m2.metric("Liquid", f"{res['Liq_gcm3'].iloc[0]:.4f}{pm('σ Liq_gcm3')} g/cm³")
                    m3.metric("Gas", f"{res['Gas_gcm3'].iloc[0]:.4f}{pm('σ Gas_gcm3')} g/cm³")
                else:
                    yerr = "σ Bulk_gcm3" if "σ Bulk_gcm3" in res else None
                    eos_chart(res.assign(homog_to=res["homog_to"].astype(str)), "T_h_C", "Bulk_gcm3", yerr=yerr,
                              color="homog_to", xtitle="Homogenisation T (°C)",
                              ytitle="Bulk density (g/cm³)" + (" ± 1σ" if yerr else ""),
                              tooltip=["Sample_ID", alt.Tooltip("Bulk_gcm3:Q", format=".4f"), "homog_to"]
                              + ([alt.Tooltip(f"{yerr}:Q", format=".4f")] if yerr else []))
                if draws:
                    st.caption(f"Monte Carlo 1σ: {e_desc}, {dist} distribution, {n_mc:,} simulations each.")
                    with st.expander("Simulated distributions"):
                        pick = st.selectbox("Inclusion", list(draws), key="e3_pick") if len(draws) > 1 else list(draws)[0]
                        allr = draws[pick]
                        long = pd.concat([pd.DataFrame({"value": allr[c_], "quantity": lab}) for c_, lab in
                                          (("T_h_C", "Input T (°C)"), ("Liq_gcm3", "Liquid (g/cm³)"),
                                           ("Gas_gcm3", "Gas (g/cm³)")) if c_ in allr])
                        st.altair_chart(alt.Chart(long).mark_bar().encode(
                            x=alt.X("value:Q", bin=alt.Bin(maxbins=30), title=None),
                            y=alt.Y("count():Q", title="Simulations"),
                        ).properties(height=180, width=200).facet(column=alt.Column("quantity:N", title=None))
                            .resolve_scale(x="independent"), width="content")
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
        st.caption("For a bulk density greater than the critical density (0.468 g/cm³) analysed at room temperature, "
                   "a double peak from liquid + vapour contributions is identified.")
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
                "calculate the third (Examples 5a and 5b). For an H₂O–CO₂ fluid, see how XH₂O changes the "
                "pressures and densities.")
    cp = _has_coolprop()
    fluid = st.radio("Fluid", ["CO2", "H2O-CO2"], horizontal=True, key="e4_fluid",
                     format_func={"CO2": "Pure CO₂ (Span & Wagner, Sterner & Pitzer)",
                                  "H2O-CO2": f"H₂O–CO₂ ({DZ06_NAME.split(',')[0]})"}.get)
    if fluid == "H2O-CO2":
        if not cp:
            st.warning(f"{DZ06_NAME} needs the CoolProp package (`conda install -c conda-forge coolprop`, then "
                       "restart the app).")
            return
        _eos_ptd_mixed()
        return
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

@st.cache_data(show_spinner=False, max_entries=64)
def _dz06_props(p_kbar, t_k, xh2o):
    """Density (g/cm³) of an H₂O–CO₂ fluid at each P (kbar), one T (K) and XH₂O (Duan & Zhang 2006)."""
    n = len(p_kbar)
    res, _, _ = call(pf.calc_prop_knownP_EOS_DZ2006, P_kbar=pd.Series(p_kbar, dtype=float),
                     T_K=pd.Series([t_k] * n, dtype=float), XH2O=pd.Series([xh2o] * n, dtype=float))
    return np.asarray(res["Density (g/cm3)"], float)


def _eos_ptd_mixed():
    """Visualise the H₂O–CO₂ EOS of Duan & Zhang (2006): how XH₂O changes pressures and fluid densities."""
    st.caption(f"{DZ06_NAME}. The lines are coloured by XH₂O (molar, in the fluid when trapped); XH₂O = 0 is pure CO₂ "
               "with the same EOS. These calculations are slow, so keep the lists short.")
    a, b = st.columns([1.4, 1])
    hloss = a.radio("The H₂O was", ["Lost from the inclusion", "Kept (as a film)"], horizontal=True, key="e4m_hloss",
                    help="Lost: the measured CO₂ density is all that is left, so the bulk density is recalculated "
                         "with the H₂O added back. Kept: H₂O is still in the inclusion as a film on the walls.") \
        == "Lost from the inclusion"
    t_amb = b.number_input("Room temperature (°C)", value=37.0, step=1.0, key="e4m_amb",
                           help="Temperature at which the CO₂ density was measured.")

    st.subheader("Calculator")
    what = st.radio("Calculate", ["Pressure", "Density"], horizontal=True, key="e4m_what",
                    format_func={"Pressure": "Entrapment pressure (from measured CO₂ density, T and XH₂O)",
                                 "Density": "Fluid density (from P, T and XH₂O)"}.get)
    c = st.columns(4)
    rho = c[0].number_input("Measured CO₂ density (g/cm³)", value=0.5, step=0.05, format="%.4f", key="e4m_rho",
                            disabled=what == "Density")
    t_c = c[1].number_input("Temperature (°C)", value=1150.0, step=10.0, key="e4m_t")
    p = c[2].number_input("Pressure (kbar)", value=1.0, step=0.1, format="%.4f", key="e4m_p",
                          disabled=what == "Pressure")
    xh = c[3].number_input("XH₂O", value=0.1, min_value=0.0, max_value=0.99, step=0.01, format="%.3f", key="e4m_xh")
    m = st.columns(3)
    try:
        with st.spinner("Calculating..."):
            if what == "Pressure":
                pm, pp = dz06_pressure((float(rho),), (t_c + 273.15,), (float(xh),), t_amb + 273.15, hloss)
                m[0].metric("Entrapment pressure, H₂O–CO₂", f"{pm[0]:.4f} kbar", help=f"{100 * pm[0]:.2f} MPa")
                m[1].metric("Pure CO₂ (same EOS)", f"{pp[0]:.4f} kbar", help=f"{100 * pp[0]:.2f} MPa")
                m[2].metric("Difference", f"{100 * (pm[0] / pp[0] - 1):+.1f}%")
            else:
                d = _dz06_props((float(p),), t_c + 273.15, float(xh))
                d0 = _dz06_props((float(p),), t_c + 273.15, 0.0)
                m[0].metric("Fluid density, H₂O–CO₂", f"{d[0]:.4f} g/cm³")
                m[1].metric("Pure CO₂ (same EOS)", f"{d0[0]:.4f} g/cm³")
                m[2].metric("Difference", f"{100 * (d[0] / d0[0] - 1):+.1f}%")
    except Exception as e:
        st.error(f"Calculation failed: {type(e).__name__}: {e}")

    st.divider()
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Isochores by XH₂O")
        x1 = sorted(_parse_list(st.text_input("XH₂O values", "0, 0.1, 0.2, 0.3", key="e4m_iso_x"), [0.0, 0.1]))
        d1 = st.number_input("Measured CO₂ density (g/cm³)", value=0.6, step=0.05, format="%.3f", key="e4m_iso_d")
        tr = st.slider("Temperature range (°C)", 32, 2000, (600, 1400), key="e4m_iso_t")
        T = np.linspace(tr[0], tr[1], 25) + 273.15
        rows = []
        with st.spinner("Calculating isochores..."):
            for x in x1:
                try:
                    pm, _ = dz06_pressure(tuple([float(d1)] * len(T)), tuple(T), tuple([float(x)] * len(T)),
                                          t_amb + 273.15, hloss)
                    rows.append(pd.DataFrame({"T (°C)": T - 273.15, "P (kbar)": pm, "XH₂O": f"{x:g}"}))
                except Exception:
                    pass
        if rows:
            st.altair_chart(alt.Chart(pd.concat(rows)).mark_line().encode(
                x="T (°C):Q", y=alt.Y("P (kbar):Q"),
                color=alt.Color("XH₂O:N", sort=[f"{x:g}" for x in x1], scale=alt.Scale(scheme="viridis"),
                                legend=alt.Legend(title="XH₂O", orient="right")),
                tooltip=["XH₂O", alt.Tooltip("T (°C):Q", format=".0f"), alt.Tooltip("P (kbar):Q", format=".3f")]
            ).properties(height=340).interactive(), width="stretch")
            st.caption(f"Entrapment pressure for a measured CO₂ density of {d1:g} g/cm³, H₂O "
                       f"{'lost' if hloss else 'kept'}.")
        else:
            st.info("Enter XH₂O values between 0 and 0.99.")
    with right:
        st.subheader("Fluid density against pressure by XH₂O")
        x2 = sorted(_parse_list(st.text_input("XH₂O values", "0, 0.1, 0.2, 0.3", key="e4m_dp_x"), [0.0, 0.1]))
        t2 = st.number_input("Temperature (°C)", value=1200.0, step=10.0, key="e4m_dp_t")
        pr = st.slider("Pressure range (kbar)", 0.0, 30.0, (0.5, 10.0), step=0.5, key="e4m_dp_p")
        crho = st.number_input("Crustal density for the depth scale (kg/m³)", value=2700.0, step=50.0,
                               key="e4m_dp_rho")
        Pk = np.linspace(max(pr[0], 0.05), pr[1], 40)
        rows = []
        with st.spinner("Calculating densities..."):
            for x in x2:
                try:
                    rows.append(pd.DataFrame({"P (kbar)": Pk, "Depth (km)": 1e5 * Pk / (9.81 * crho),
                                              "Density (g/cm³)": _dz06_props(tuple(Pk), t2 + 273.15, float(x)),
                                              "XH₂O": f"{x:g}"}))
                except Exception:
                    pass
        if rows:
            st.altair_chart(alt.Chart(pd.concat(rows)).mark_line().encode(
                x=alt.X("P (kbar):Q"), y=alt.Y("Density (g/cm³):Q"),
                color=alt.Color("XH₂O:N", sort=[f"{x:g}" for x in x2], scale=alt.Scale(scheme="viridis"),
                                legend=alt.Legend(title="XH₂O", orient="top")),
                tooltip=["XH₂O", alt.Tooltip("P (kbar):Q", format=".2f"), alt.Tooltip("Depth (km):Q", format=".1f"),
                         alt.Tooltip("Density (g/cm³):Q", format=".3f")]
            ).properties(height=340).interactive(), width="stretch")
            st.caption(f"Bulk density of the H₂O–CO₂ fluid at {t2:g} °C. Depth at {crho:g} kg/m³: "
                       f"1 kbar ≈ {1e5 / (9.81 * crho):.2f} km (shown when you hover).")
        else:
            st.info("Enter XH₂O values between 0 and 0.99.")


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
# FI re-equilibration (Examples 9a-c): stretching of CO2 fluid inclusions in olivine by power-law creep, with RelaxiFI
# (DeVitre & Wieser), based on Wanamaker & Evans (1989).

RELAX_PAGES = {
    "Stretching during ascent": "relax_ascent",
    "Stretching at the surface": "relax_surface",
    "Stretching during stalling": "relax_stalling",
}
TIME_UNITS = {"seconds": 1.0, "minutes": 60.0, "hours": 3600.0, "days": 86400.0, "years": 365.25 * 86400.0}
RK_METHODS = {"RK1": "Euler (RK1)", "RK2": "Heun (RK2)", "RK3": "RK3", "RK4": "RK4"}


def _relax_intro():
    st.caption("Models how CO₂ fluid inclusions in olivine stretch by power-law creep when their internal pressure "
               "is higher than the pressure outside, lowering the CO₂ density and so the depth you would calculate. "
               "RelaxiFI (DeVitre & Wieser), based on Wanamaker & Evans (1989); for CO₂ inclusions in olivine only.")


def _time_input(key, value, unit):
    a, b = st.columns([1.3, 1])
    v = a.number_input("Time", value=float(value), min_value=0.0, key=key + "_v", format="%g")
    u = b.selectbox("Unit", list(TIME_UNITS), index=list(TIME_UNITS).index(unit), key=key + "_u")
    return v * TIME_UNITS[u], u, f"{v:g} {u}"


def _fi_size(key, r_um, b_um, list_ok=False):
    a, b = st.columns(2)
    if list_ok:
        r = _parse_list(a.text_input("Inclusion radii (µm)", str(r_um), key=key + "_r"), [1.0])
        d = _parse_list(b.text_input("Distances to defect (µm)", str(b_um), key=key + "_b",
                                     help="Distance from the inclusion's centre to the nearest crystal defect."),
                        [100.0])
        return [x * 1e-6 for x in r], [x * 1e-6 for x in d]
    r = a.number_input("Inclusion radius (µm)", value=float(r_um), min_value=0.01, key=key + "_r", format="%g")
    d = b.number_input("Distance to defect (µm)", value=float(b_um), min_value=0.1, key=key + "_b",
                       format="%g", help="Distance from the inclusion's centre to the nearest crystal defect.")
    return r * 1e-6, d * 1e-6


def _rk_method(key, default="RK1"):
    return st.selectbox("Numerical method", list(RK_METHODS), index=list(RK_METHODS).index(default),
                        format_func=RK_METHODS.get, key=key,
                        help="How the change in radius is integrated over each step. More steps make any method "
                             "more accurate.")


def _crust_config(crust):
    return pf.config_crustalmodel(**crust)


def _depth_from_P(P_MPa, crust):
    d, _, _ = call(pf.convert_pressure_to_depth, P_kbar=pd.Series(np.atleast_1d(P_MPa), dtype=float) / 100, **crust)
    return np.asarray(d, float)


def _line_chart(df, x, y, color, xtitle, ytitle, dash=None, reverse_x=False, height=260):
    enc = dict(x=alt.X(f"{x}:Q", title=xtitle, scale=alt.Scale(reverse=reverse_x)),
               y=alt.Y(f"{y}:Q", title=ytitle, scale=alt.Scale(zero=False)),
               color=alt.Color(f"{color}:N", legend=alt.Legend(orient="top")),
               tooltip=[color] + ([dash] if dash else []) + [alt.Tooltip(f"{x}:Q", format=".4g"),
                                                            alt.Tooltip(f"{y}:Q", format=".5g")])
    if dash:
        enc["strokeDash"] = alt.StrokeDash(f"{dash}:N", legend=alt.Legend(orient="top"))
    return alt.Chart(df).mark_line(point=len(df) <= 200).encode(**enc).properties(height=height).interactive()


def page_relax(name):
    st.header(name)
    _relax_intro()
    globals()[RELAX_PAGES[name]]()


def relax_ascent():
    st.markdown("An inclusion trapped at the starting depth rises at a constant rate at constant temperature. "
                "The pressure outside falls with depth, so the inclusion stretches on the way up (Example 9a: a 1 µm "
                "inclusion, 100 µm from the rim, rising from 10 km at 1 m/s, Hawaiian-style, at 1200 °C).")
    left, right = st.columns([1, 1.5], gap="large")
    with left:
        t_c = st.number_input("Temperature (°C)", value=1200.0, step=10.0, key="ra_t")
        R_m, b_m = _fi_size("ra", 1, 100)
        rates = _parse_list(st.text_input("Ascent rates (m/s)", "1", key="ra_rates",
                                          help="Several, separated by commas, to compare them (e.g. 0.01, 0.1, 1)."),
                            [1.0])
        a, b, c = st.columns(3)
        d0 = a.number_input("Start depth (km)", value=10.0, min_value=0.1, key="ra_d0")
        d1 = b.number_input("End depth (km)", value=0.0, min_value=0.0, key="ra_d1")
        n = int(c.number_input("Steps", value=20, min_value=3, max_value=5000, key="ra_n",
                               help="More is better, especially for slow ascent."))
        crust, c_desc = crust_input("ra_c", mc=True)
        eos = eos_choice("ra_eos", label="CO₂ equation of state")
        method = _rk_method("ra_m", "RK4")
        upd = st.checkbox("Keep the distance to the defect at 1000 × the radius as the inclusion grows",
                          key="ra_upd", help="DiadFit's update_b.")
        go = st.button(f"Run {len(rates)} model{'s' if len(rates) > 1 else ''}", type="primary", key="ra_go")
    if go:
        if d1 >= d0:
            right.error("The start depth must be deeper than the end depth.")
            return
        out, rows = [], []
        with right, st.spinner("Modelling..."):
            for r in rates:
                try:
                    res, _, _ = call(pf.stretch_in_ascent, R_m=R_m, b_m=b_m, T_K=t_c + 273.15, ascent_rate_ms=r,
                                     depth_path_ini_fin_step=[d0, d1, n], crustal_model_config=_crust_config(crust),
                                     EOS=eos, plotfig=False, report_results="fullpath", method=method, update_b=upd)
                except BaseException as e:  # DiadFit raises a bare Warning for too few steps
                    st.error(f"{r:g} m/s: {type(e).__name__}: {e}")
                    continue
                res = res.astype({c_: float for c_ in res.columns if c_ != "Step"}, errors="ignore")
                res.insert(0, "Ascent rate (m/s)", f"{r:g}")
                out.append(res)
                rho0, rho1 = res["CO2_dens_gcm3"].iloc[0], res["CO2_dens_gcm3"].iloc[-1]
                p_app, _, _ = call(pf.calculate_P_for_rho_T, CO2_dens_gcm3=rho1, T_K=t_c + 273.15, EOS=eos)
                d_app = _depth_from_P(float(p_app["P_MPa"].iloc[0]), crust)[0]
                rows.append({"Ascent rate (m/s)": r, "Decompression rate (MPa/s)": (res["Pexternal(MPa)"].iloc[0]
                             - res["Pexternal(MPa)"].iloc[-1]) / max(res["Time(s)"].iloc[-1], 1e-12),
                             "Time (hours)": res["Time(s)"].iloc[-1] / 3600,
                             "Density start (g/cm³)": rho0, "Density end (g/cm³)": rho1,
                             "Density change (%)": 100 * (rho1 - rho0) / rho0,
                             "Radius change (%)": 100 * res["ΔR/R0 (fractional change in radius)"].iloc[-1],
                             "Apparent entrapment depth (km)": d_app, "True entrapment depth (km)": d0})
        if out:
            ss.ra_res = (pd.concat(out, ignore_index=True), pd.DataFrame(rows),
                         f"{t_c:g} °C; R = {R_m * 1e6:g} µm; b = {b_m * 1e6:g} µm; {EOS_NAMES[eos]}; "
                         f"{RK_METHODS[method]}; crust: {c_desc}")
    if "ra_res" not in ss:
        right.info("Set the conditions, then run the model.")
        return
    res, summ, desc = ss.ra_res
    with right:
        st.caption(desc)
        st.dataframe(summ.style.format(precision=4), hide_index=True)
        rr = res.assign(**{"ΔR/R0 (%)": 100 * res["ΔR/R0 (fractional change in radius)"]})
        a, b = st.columns(2)
        a.altair_chart(_line_chart(rr, "Depth(km)", "ΔR/R0 (%)", "Ascent rate (m/s)", "Depth (km)",
                                   "Change in radius (%)", reverse_x=True), width="stretch")
        b.altair_chart(_line_chart(rr, "Depth(km)", "CO2_dens_gcm3", "Ascent rate (m/s)", "Depth (km)",
                                   "CO₂ density (g/cm³)", reverse_x=True), width="stretch")
        st.caption("Apparent entrapment depth: the depth you would calculate from the final density at this "
                   "temperature, with the same crustal model.")
        with st.expander("All steps"):
            st.dataframe(res, hide_index=True)
        st.download_button("Download (Excel)", to_excel({"Summary": summ, "All_steps": res}),
                           file_name="FI_stretching_ascent.xlsx", type="primary", key="ra_dl")


def relax_surface():
    st.markdown("An inclusion sits at constant temperature and constant outside pressure, e.g. in a slowly cooling "
                "lava flow at the surface (Example 9b: a 1 µm inclusion, 1000 µm from the rim, trapped at ~30 km and "
                "held at 1200 °C at the surface for a day).")
    left, right = st.columns([1, 1.5], gap="large")
    with left:
        crust, c_desc = crust_input("rs_c", mc=True)
        how = st.radio("Starting internal pressure from", ["Entrapment depth", "Pressure"], horizontal=True,
                       key="rs_how")
        if how == "Entrapment depth":
            d_trap = st.number_input("Entrapment depth (km)", value=30.0, min_value=0.0, key="rs_d")
            try:
                p_trap = 100 * float(pf.find_P_for_kmdepth(target_depth_km=float(d_trap),
                                                           crustal_model_config=_crust_config(crust),
                                                           tolerance=0.001)[0])
            except Exception as e:
                st.error(f"Could not find the pressure at {d_trap:g} km: {type(e).__name__}: {e}")
                return
            st.caption(f"= {p_trap:.0f} MPa with this crustal model.")
        else:
            p_trap = st.number_input("Internal pressure (MPa)", value=824.0, min_value=0.0, key="rs_p")
            d_trap = float(_depth_from_P(p_trap, crust)[0])
        p_ext = st.number_input("Outside pressure (MPa)", value=0.0, min_value=0.0, key="rs_pext",
                                help="0 at the surface.")
        t_c = st.number_input("Temperature (°C)", value=1200.0, step=10.0, key="rs_t")
        R_m, b_m = _fi_size("rs", 1, 1000)
        tot, unit, t_desc = _time_input("rs_time", 1, "days")
        a, b = st.columns(2)
        n = int(a.number_input("Steps", value=100, min_value=2, max_value=20000, key="rs_n"))
        with b:
            method = _rk_method("rs_m", "RK1")
        eos = eos_choice("rs_eos", label="CO₂ equation of state")
        go = st.button("Run the model", type="primary", key="rs_go")
    if go:
        with right, st.spinner("Modelling..."):
            try:
                res, _, _ = call(pf.stretch_at_constant_Pext, R_m=R_m, b_m=b_m, T_K=t_c + 273.15,
                                 Pinternal_MPa=p_trap, Pexternal_MPa=p_ext, totaltime_s=tot, steps=n, EOS=eos,
                                 method=method, plotfig=False)
            except Exception as e:
                st.error(f"Model failed: {type(e).__name__}: {e}")
                return
        res = res.copy()
        res[f"Time ({unit})"] = res["Time(s)"] / TIME_UNITS[unit]
        res["Apparent depth (km)"] = _depth_from_P(res["Pinternal(MPa)"], crust)
        ss.rs_res = (res, d_trap, unit, f"{t_c:g} °C for {t_desc}; R = {R_m * 1e6:g} µm; b = {b_m * 1e6:g} µm; "
                     f"P outside {p_ext:g} MPa; {EOS_NAMES[eos]}; {RK_METHODS[method]}; crust: {c_desc}")
    if "rs_res" not in ss:
        right.info("Set the conditions, then run the model.")
        return
    res, d_trap, unit, desc = ss.rs_res
    with right:
        st.caption(desc)
        rho0, rho1 = res["CO2_dens_gcm3"].iloc[0], res["CO2_dens_gcm3"].iloc[-1]
        d1 = res["Apparent depth (km)"].iloc[-1]
        m = st.columns(3)
        m[0].metric("CO₂ density", f"{rho1:.4f} g/cm³", f"{100 * (rho1 - rho0) / rho0:.1f}%")
        m[1].metric("Apparent depth", f"{d1:.1f} km", f"{d1 - d_trap:.1f} km")
        m[2].metric("Depth underestimated by", f"{100 * (d_trap - d1) / d_trap:.0f}%" if d_trap else "–")
        st.caption("Apparent depth: from the inclusion's internal pressure at the model temperature, with the same "
                   "crustal model (as in Example 9b).")
        tc = f"Time ({unit})"
        res["Run"] = "model"
        a, b = st.columns(2)
        a.altair_chart(_line_chart(res, tc, "Apparent depth (km)", "Run", tc, "Apparent depth (km)")
                       .encode(color=alt.value("#d62728")), width="stretch")
        b.altair_chart(_line_chart(res, tc, "CO2_dens_gcm3", "Run", tc, "CO₂ density (g/cm³)")
                       .encode(color=alt.value("black")), width="stretch")
        with st.expander("All steps"):
            st.dataframe(res.drop(columns=["Run"]), hide_index=True)
        st.download_button("Download (Excel)", to_excel({"Stretching": res.drop(columns=["Run"])}),
                           file_name="FI_stretching_surface.xlsx", type="primary", key="rs_dl")


# Glass/melt MgO thermometers for Hawaiian tholeiites: name -> (slope, intercept, round to 10 °C?, citation)
MGO_THERMOMETERS = {
    "Helz & Thornber (1987): 20.1 × MgO + 1014": (20.1, 1014.0, False, "Helz and Thornber, 1987"),
    "Shea et al. (2022): 21.2 × MgO + 1017": (21.2, 1017.0, True, "Shea et al., 2022"),
}


def _mgo_temp(mgo, name):
    a, c, rnd, _ = MGO_THERMOMETERS[name]
    t = a * mgo + c
    return round(t, -1) if rnd else round(t)


def _reservoir(key, label, depth, mgo, thermometer):
    """Depth and temperature (°C) of a reservoir; the temperature is typed in, or calculated from melt MgO."""
    st.markdown(f"**{label}**")
    d = st.number_input("Depth (km)", value=float(depth), min_value=0.0, key=key + "_d")
    how = st.radio("Temperature from", ["Melt MgO", "Temperature"], horizontal=True, key=key + "_how")
    if how == "Melt MgO":
        a, b = st.columns(2)
        m = a.number_input("Melt MgO (wt%)", value=float(mgo), min_value=0.0, step=0.5, key=key + "_mgo")
        t = _mgo_temp(m, thermometer)
        b.metric(f"Temp (using {MGO_THERMOMETERS[thermometer][3]})", f"{t:g} °C")
    else:
        t = st.number_input("Temperature (°C)", value=float(_mgo_temp(mgo, thermometer)), step=10.0,
                            key=key + "_t")
    return d, t


def relax_stalling():
    st.markdown("An inclusion trapped in a deeper reservoir is carried to a shallower one and stored there. Its "
                "internal pressure is now higher than the pressure around it, so it stretches over time (Example "
                "9c: inclusions trapped in Kīlauea's South Caldera reservoir, 4 km, stored in the Halemaʻumaʻu "
                "reservoir, 1 km, for 2 years).")
    left, right = st.columns([1, 1.5], gap="large")
    with left:
        ryan = next(k for k, v in CRUST_MODELS.items() if v == "ryan_lerner")
        ss.setdefault("rt_c_model", ryan)
        crust, c_desc = crust_input("rt_c", mc=True)
        eos = eos_choice("rt_eos", label="CO₂ equation of state")
        thermo = st.selectbox("MgO thermometer", list(MGO_THERMOMETERS), key="rt_thermo",
                              help="Used when a reservoir's temperature comes from melt MgO. Both are calibrated "
                                   "on Kīlauea compositions. Shea et al. (2022) is the one used in Example 9c, "
                                   "rounded to the nearest 10 °C as there.")
        d_trap, t_trap = _reservoir("rt_trap", "Where it was trapped", 4, 13, thermo)
        d_store, t_store = _reservoir("rt_store", "Where it is stored", 1, 6.5, thermo)
        try:
            cfg = _crust_config(crust)
            p_trap = 100 * float(pf.find_P_for_kmdepth(target_depth_km=float(d_trap), crustal_model_config=cfg,
                                                       tolerance=0.001)[0])
            p_store = 100 * float(pf.find_P_for_kmdepth(target_depth_km=float(d_store), crustal_model_config=cfg,
                                                        tolerance=0.001)[0])
            rho0 = float(np.ravel(call(pf.calculate_rho_for_P_T, EOS=eos, P_kbar=p_trap / 100,
                                       T_K=t_trap + 273.15)[0])[0])
            p_int = float(call(pf.calculate_P_for_rho_T, EOS=eos, CO2_dens_gcm3=rho0,
                               T_K=t_store + 273.15)[0]["P_MPa"].iloc[0])
        except Exception as e:
            st.error(f"Could not set up the reservoirs: {type(e).__name__}: {e}")
            return
        st.caption(f"Trapped at {p_trap:.0f} MPa and {t_trap:g} °C → CO₂ density {rho0:.4f} g/cm³. At "
                   f"{t_store:g} °C its internal pressure is {p_int:.0f} MPa, against {p_store:.0f} MPa outside.")
        Rs, bs = _fi_size("rt", "1, 20", "50, 100, 250, 500", list_ok=True)
        tot, unit, t_desc = _time_input("rt_time", 2, "years")
        a, b = st.columns(2)
        n = int(a.number_input("Steps", value=1000, min_value=10, max_value=20000, key="rt_n",
                               help="More is better but slower."))
        with b:
            method = _rk_method("rt_m", "RK1")
        n_runs = len(Rs) * len(bs)
        go = st.button(f"Run {n_runs} model{'s' if n_runs > 1 else ''}", type="primary", key="rt_go")
    if go:
        out, rows = [], []
        with right:
            bar = st.progress(0.0, text="Modelling...")
            k = 0
            for R in Rs:
                for bb in bs:
                    k += 1
                    bar.progress(k / n_runs, text=f"R = {R * 1e6:g} µm, b = {bb * 1e6:g} µm ({k} of {n_runs})")
                    try:
                        res, _, _ = call(pf.stretch_at_constant_Pext, R_m=R, b_m=bb, T_K=t_store + 273.15,
                                         Pinternal_MPa=p_int, Pexternal_MPa=p_store, totaltime_s=tot, steps=n,
                                         EOS=eos, method=method, plotfig=False)
                    except Exception as e:
                        st.warning(f"R = {R * 1e6:g} µm, b = {bb * 1e6:g} µm: {type(e).__name__}: {e}")
                        continue
                    res = res.copy()
                    # pressure and depth you would calculate from the density, at the trapping temperature
                    pt, _, _ = call(pf.calculate_P_for_rho_T, EOS=eos, CO2_dens_gcm3=res["CO2_dens_gcm3"],
                                    T_K=t_trap + 273.15)
                    res["P at trapping T (MPa)"] = np.asarray(pt["P_MPa"], float)
                    res["Deviation from entrapment P (%)"] = 100 - 100 * res["P at trapping T (MPa)"] / p_trap
                    res["Apparent depth at trapping T (km)"] = _depth_from_P(res["P at trapping T (MPa)"], crust)
                    res[f"Time ({unit})"] = res["Time(s)"] / TIME_UNITS[unit]
                    res.insert(0, "Distance (µm)", f"{bb * 1e6:g}")
                    res.insert(0, "Radius (µm)", f"{R * 1e6:g}")
                    out.append(res)
                    rows.append({"Radius (µm)": R * 1e6, "Distance (µm)": bb * 1e6,
                                 "Density end (g/cm³)": res["CO2_dens_gcm3"].iloc[-1],
                                 "Density change (%)": 100 * (res["CO2_dens_gcm3"].iloc[-1] - rho0) / rho0,
                                 "Deviation from entrapment P (%)": res["Deviation from entrapment P (%)"].iloc[-1],
                                 "Apparent depth (km)": res["Apparent depth at trapping T (km)"].iloc[-1],
                                 "True entrapment depth (km)": d_trap})
            bar.empty()
        if out:
            ss.rt_res = (pd.concat(out, ignore_index=True), pd.DataFrame(rows), unit,
                         f"Trapped at {d_trap:g} km, {t_trap:g} °C; stored at {d_store:g} km, {t_store:g} °C for "
                         f"{t_desc}; {EOS_NAMES[eos]}; {RK_METHODS[method]}; crust: {c_desc}")
    if "rt_res" not in ss:
        right.info("Set the reservoirs and inclusions, then run the models.")
        return
    res, summ, unit, desc = ss.rt_res
    with right:
        st.caption(desc)
        st.dataframe(summ.style.format(precision=4), hide_index=True)
        tc = f"Time ({unit})"
        a, b = st.columns(2)
        a.altair_chart(_line_chart(res, tc, "CO2_dens_gcm3", "Radius (µm)", tc, "CO₂ density (g/cm³)",
                                   dash="Distance (µm)"), width="stretch")
        b.altair_chart(_line_chart(res, tc, "Deviation from entrapment P (%)", "Radius (µm)", tc,
                                   "Deviation from entrapment pressure (%)", dash="Distance (µm)"), width="stretch")
        st.caption("Deviation: how much lower the pressure calculated from the density at the trapping temperature "
                   "is than the true entrapment pressure. Colour: inclusion radius; line style: distance to "
                   "defect.")
        with st.expander("All steps"):
            st.dataframe(res, hide_index=True)
        st.download_button("Download (Excel)", to_excel({"Summary": summ, "All_steps": res}),
                           file_name="FI_stretching_stalling.xlsx", type="primary", key="rt_dl")



# %% ----------------------------------------------------------------
# H2O in glasses (Example 4a): area of the H2O peak (~3550 cm-1) relative to the silicate peaks (~300-1250 cm-1),
# with DiadFit's fit_area_for_silicate_region / fit_area_for_water_region.

H2O_PAGES = {"H₂O and silicate peak areas": "h2o_areas"}
SIL_PRESETS = {
    "Basalt (Schiavi et al. 2018)": "sil_bck_pos_Schiavi_basalt",
    "Basanite (Schiavi et al. 2018)": "sil_bck_pos_Schiavi_basanite",
    "Andesite (Schiavi et al. 2018)": "sil_bck_pos_Schiavi_andesite",
    "Rhyolite (Schiavi et al. 2018)": "sil_bck_pos_Schiavi_rhyolite",
}
SIL_WINDOWS = (("Low", "h2_lo", "lower_range_sil"), ("Mid 1", "h2_m1", "mid_range1_sil"),
               ("Mid 2", "h2_m2", "mid_range2_sil"), ("High", "h2_up", "upper_range_sil"))


H2O_EXAMPLE_NAME = "ETFS_OL39_MI7_50X_GLASS.txt"
# Example 4a's glass spectrum (two tab-separated columns, no header)
H2O_EXAMPLE_TXT = """\
141.690140	4784.763
146.617945	4772.446
151.543265	4781.007
156.466102	4759.130
161.386455	4728.442
166.304326	4640.978
171.219714	4577.453
176.132620	4565.941
181.043044	4575.883
185.950987	4575.633
190.856449	4584.779
195.759431	4537.399
200.659933	4439.265
205.557956	4389.947
210.453500	4331.399
215.346565	4312.324
220.237153	4268.269
225.125263	4241.307
230.010896	4185.477
234.894053	4138.517
239.774734	4068.338
244.652940	4034.923
249.528671	3998.961
254.401927	3997.532
259.272711	3960.348
264.141021	3982.881
269.006858	3993.440
273.870224	3960.382
278.731119	3947.860
283.589542	3918.915
288.445496	3896.779
293.298980	3851.502
298.149996	3825.285
302.998543	3779.648
307.844623	3778.687
312.688235	3758.777
317.529382	3740.065
322.368062	3730.369
327.204278	3699.851
332.038030	3679.803
336.869318	3688.271
341.698143	3699.918
346.524506	3699.173
351.348408	3701.910
356.169848	3695.571
360.988829	3669.364
365.805350	3686.008
370.619413	3660.044
375.431018	3623.410
380.240166	3595.476
385.046858	3578.304
389.851093	3558.956
394.652875	3549.735
399.452202	3554.331
404.249076	3535.521
409.043497	3572.511
413.835467	3565.001
418.624985	3596.072
423.412054	3637.583
428.196673	3630.806
432.978845	3648.640
437.758568	3671.966
442.535845	3666.788
447.310675	3665.166
452.083061	3662.068
456.853002	3649.930
461.620500	3642.124
466.385556	3634.861
471.148170	3605.960
475.908343	3615.342
480.666076	3604.663
485.421370	3636.090
490.174226	3639.827
494.924645	3652.541
499.672627	3669.032
504.418175	3658.901
509.161287	3667.751
513.901966	3660.680
518.640213	3664.804
523.376028	3665.508
528.109412	3627.857
532.840366	3601.715
537.568892	3571.484
542.294989	3548.097
547.018660	3508.336
551.739905	3487.544
556.458724	3479.634
561.175120	3448.790
565.889093	3440.647
570.600643	3434.506
575.309773	3399.349
580.016482	3379.989
584.720773	3347.364
589.422645	3322.281
594.122101	3248.316
598.819140	3166.187
603.513765	3097.667
608.205976	3032.778
612.895773	2992.191
617.583159	2919.207
622.268134	2877.362
626.950700	2826.531
631.630856	2828.152
636.308605	2774.425
640.983947	2760.194
645.656884	2764.346
650.327417	2762.745
654.995546	2758.307
659.661273	2797.139
664.324598	2799.692
668.985524	2829.933
673.644051	2802.582
678.300180	2797.575
682.953911	2745.531
687.605248	2732.443
692.254189	2715.449
696.900738	2684.960
701.544894	2644.807
706.186659	2642.219
710.826033	2611.735
715.463019	2603.725
720.097617	2584.517
724.729829	2569.277
729.359655	2560.785
733.987097	2535.849
738.612155	2528.909
743.234832	2500.037
747.855128	2478.415
752.473044	2453.018
757.088582	2421.709
761.701742	2388.740
766.312526	2370.921
770.920936	2343.903
775.526971	2311.979
780.130634	2291.956
784.731926	2267.743
789.330847	2286.055
793.927400	2265.930
798.521585	2258.782
803.113403	2248.664
807.702856	2255.405
812.289945	2253.060
816.874671	2267.160
821.457036	2259.574
826.037040	2279.483
830.614685	2279.800
835.189972	2325.253
839.762903	2351.871
844.333478	2379.949
848.901698	2403.249
853.467566	2444.278
858.031083	2478.610
862.592248	2514.595
867.151065	2564.085
871.707534	2605.467
876.261656	2661.928
880.813432	2695.445
885.362865	2725.144
889.909955	2752.690
894.454703	2828.275
898.997112	2829.886
903.537181	2878.123
908.074912	2879.406
912.610307	2901.265
917.143368	2919.259
921.674094	2924.177
926.202488	2938.774
930.728551	2950.087
935.252284	2967.393
939.773688	3002.277
944.292765	3002.667
948.809517	3025.809
953.323943	3055.685
957.836047	3081.693
962.345828	3086.682
966.853289	3094.953
971.358431	3130.346
975.861255	3155.324
980.361762	3158.872
984.859954	3179.251
989.355832	3195.508
993.849397	3235.869
998.340651	3238.883
1002.829595	3231.388
1007.316231	3176.101
1011.800560	3145.727
1016.282582	3086.308
1020.762301	3009.490
1025.239716	2939.596
1029.714829	2893.383
1034.187642	2829.188
1038.658156	2765.343
1043.126373	2699.316
1047.592293	2676.503
1052.055918	2643.271
1056.517250	2600.072
1060.976290	2537.372
1065.433039	2505.767
1069.887498	2453.920
1074.339670	2392.604
1078.789555	2327.704
1083.237155	2297.320
1087.682471	2217.525
1092.125505	2167.178
1096.566257	2111.987
1101.004730	2055.761
1105.440925	2004.162
1109.874843	1961.495
1114.306486	1907.590
1118.735855	1868.515
1123.162951	1833.103
1127.587776	1798.137
1132.010331	1755.608
1136.430618	1758.027
1140.848637	1721.676
1145.264392	1704.555
1149.677882	1665.848
1154.089110	1635.234
1158.498076	1609.385
1162.904783	1596.223
1167.309231	1572.574
1171.711422	1544.333
1176.111358	1538.348
1180.509039	1526.096
1184.904468	1527.229
1189.297646	1503.172
1193.688574	1493.514
1198.077253	1476.091
1202.463686	1460.053
1206.847873	1470.244
1211.229816	1469.418
1215.609516	1459.641
1219.986976	1438.595
1224.362195	1436.361
1228.735177	1433.512
1233.105921	1423.153
1237.474431	1411.925
1241.840706	1394.798
1246.204749	1383.130
1250.566561	1399.004
1254.926143	1383.181
1259.283497	1401.146
1263.638625	1385.318
1267.991527	1362.768
1272.342206	1368.860
1276.690663	1369.021
1281.036899	1370.430
1285.380915	1369.099
1289.722714	1376.174
1294.062296	1357.674
1298.399664	1365.875
1302.734818	1370.502
1307.067760	1374.180
1311.398491	1360.335
1315.727014	1364.002
1320.053329	1364.010
1324.377438	1365.920
1328.699342	1360.170
1333.019043	1363.796
1337.336543	1363.368
1341.651842	1373.999
1345.964943	1359.173
1350.275847	1374.145
1354.584555	1369.161
1358.891068	1368.358
1363.195389	1366.565
1367.497519	1370.702
1371.797459	1363.756
1376.095210	1378.496
1380.390775	1570.488
1384.684154	1506.414
1388.975350	1428.393
1393.264363	1399.308
1397.551196	1362.656
1401.835849	1367.342
1406.118324	1366.295
1410.398623	1364.931
1414.676747	1366.694
1418.952697	1380.335
1423.226476	1389.436
1427.498084	1374.634
1431.767524	1377.769
1436.034796	1373.727
1440.299902	1376.541
1444.562843	1382.487
1448.823622	1388.694
1453.082239	1388.761
1457.338696	1387.463
1461.592995	1378.760
1465.845137	1386.727
1470.095124	1378.466
1474.342957	1374.309
1478.588637	1384.316
1482.832166	1379.671
1487.073546	1363.978
1491.312778	1371.600
1495.549863	1367.072
1499.784804	1385.919
1504.017601	1382.056
1508.248256	1387.191
1512.476771	1393.678
1516.703147	1376.952
1520.927386	1380.484
1525.149489	1373.851
1529.369457	1375.001
1533.587292	1364.762
1537.802996	1368.191
1542.016571	1362.656
1546.228016	1366.594
1550.437335	1360.289
1554.644529	1357.671
1558.849599	1366.399
1563.052546	1349.350
1567.253373	1355.001
1571.452080	1348.767
1575.648669	1357.075
1579.843142	1354.241
1584.035501	1340.984
1588.225746	1358.207
1592.413879	1363.871
1596.599902	1366.460
1600.783816	1335.732
1604.965623	1340.109
1609.145324	1371.544
1613.322921	1363.601
1617.498415	1364.244
1621.671808	1365.735
1625.843101	1357.519
1630.012296	1356.300
1634.179395	1348.046
1638.344398	1349.764
1642.507307	1340.333
1646.668124	1336.677
1650.826851	1343.870
1654.983488	1340.198
1659.138038	1336.661
1663.290501	1341.604
1667.440880	1337.889
1671.589176	1328.250
1675.735390	1337.829
1679.879524	1332.832
1684.021579	1335.183
1688.161558	1325.539
1692.299460	1321.935
1696.435289	1321.057
1700.569045	1320.015
1704.700729	1311.809
1708.830345	1321.581
1712.957892	1301.576
1717.083372	1282.168
1721.206788	1276.548
1725.328139	1277.231
1729.447429	1283.657
1733.564658	1284.679
1737.679829	1293.459
1741.792941	1300.407
1745.903998	1306.089
1750.013000	1311.438
1754.119949	1316.556
1758.224846	1303.824
1762.327693	1311.647
1766.428492	1311.513
1770.527244	1311.021
1774.623950	1301.800
1778.718612	1300.556
1782.811231	1288.837
1786.901810	1301.230
1790.990349	1284.121
1795.076850	1284.552
1799.161314	1285.016
1803.243743	1294.251
1807.324139	1294.901
1811.402502	1289.305
1815.478835	1285.074
1819.553139	1296.179
1823.625415	1296.498
1827.695666	1290.537
1831.763891	1292.666
1835.830094	1295.467
1839.894274	1286.405
1843.956435	1285.441
1848.016577	1285.780
1852.074702	1284.811
1856.130811	1278.703
1860.184906	1287.556
1864.236989	1286.339
1868.287060	1274.193
1872.335122	1279.785
1876.381175	1283.717
1880.425221	1283.109
1884.467263	1280.777
1888.507300	1284.822
1892.545335	1286.426
1896.581370	1288.051
1900.615405	1285.283
1904.647442	1295.820
1908.677483	1293.277
1912.705529	1293.629
1916.731582	1292.932
1920.755643	1281.525
1924.777713	1289.125
1928.797794	1280.086
1932.815888	1290.028
1936.831996	1289.374
1940.846119	1276.994
1944.858260	1274.230
1948.868418	1282.264
1952.876597	1281.319
1956.882797	1273.643
1960.887020	1279.651
1964.889267	1279.365
1968.889540	1290.173
1972.887840	1285.530
1976.884169	1293.763
1980.878528	1292.926
1984.870918	1288.454
1988.861342	1287.193
1992.849801	1291.383
1996.836295	1301.811
2000.820827	1285.764
2004.803398	1300.048
2008.784009	1286.577
2012.762662	1288.996
2016.739359	1287.143
2020.714100	1287.329
2024.686888	1284.906
2028.657723	1278.994
2032.626608	1288.276
2036.593543	1277.994
2040.558530	1275.171
2044.521571	1279.819
2048.482667	1271.694
2052.441819	1280.921
2056.399030	1281.298
2060.354299	1284.667
2064.307629	1273.254
2068.259022	1281.541
2072.208478	1277.874
2076.156000	1284.161
2080.101588	1277.363
2084.045244	1264.784
2087.986969	1272.804
2091.926766	1276.958
2095.864635	1277.104
2099.800577	1268.864
2103.734595	1266.138
2107.666689	1271.712
2111.596862	1280.192
2115.525114	1255.538
2119.451447	1267.149
2123.375863	1271.120
2127.298362	1271.264
2131.218947	1266.240
2135.137618	1270.356
2139.054378	1276.669
2142.969227	1256.204
2146.882167	1275.657
2150.793199	1260.782
2154.702326	1256.211
2158.609547	1252.232
2162.514866	1256.253
2166.418282	1255.081
2170.319798	1254.638
2174.219415	1250.325
2178.117134	1253.678
2182.012958	1256.533
2185.906886	1249.072
2189.798921	1237.981
2193.689064	1255.784
2197.577316	1254.919
2201.463680	1246.047
2205.348155	1245.546
2209.230744	1250.530
2213.111449	1255.087
2216.990270	1253.615
2220.867209	1253.203
2224.742267	1259.416
2228.615446	1251.849
2232.486747	1251.111
2236.356171	1249.931
2240.223721	1246.936
2244.089396	1250.647
2247.953200	1240.567
2251.815133	1241.619
2255.675196	1230.681
2259.533391	1239.451
2263.389719	1233.884
2267.244182	1229.568
2271.096782	1230.913
2274.947518	1234.814
2278.796394	1238.475
2282.643410	1250.727
2286.488567	1244.176
2290.331868	1244.941
2294.173313	1236.668
2298.012903	1245.836
2301.850641	1245.175
2305.686528	1239.870
2309.520564	1241.238
2313.352752	1250.344
2317.183092	1241.366
2321.011587	1238.891
2324.838237	1243.093
2328.663044	1232.448
2332.486009	1248.291
2336.307133	1232.911
2340.126419	1230.345
2343.943867	1234.499
2347.759478	1240.624
2351.573255	1226.872
2355.385198	1234.454
2359.195309	1240.761
2363.003588	1237.354
2366.810039	1233.723
2370.614661	1236.264
2374.417456	1234.923
2378.218426	1230.959
2382.017572	1231.212
2385.814896	1231.496
2389.610397	1234.701
2393.404079	1231.988
2397.195942	1231.122
2400.985988	1231.214
2404.774218	1230.703
2408.560633	1228.699
2412.345235	1230.983
2416.128025	1228.396
2419.909005	1232.528
2423.688175	1219.259
2427.465537	1224.002
2431.241093	1224.213
2435.014844	1226.363
2438.786790	1236.693
2442.556934	1238.580
2446.325277	1240.068
2450.091820	1235.350
2453.856565	1241.638
2457.619512	1233.276
2461.380663	1230.602
2465.140020	1227.304
2468.897584	1226.561
2472.653355	1232.190
2476.407336	1230.842
2480.159528	1230.157
2483.909932	1254.044
2487.658549	1224.072
2491.405381	1220.546
2495.150429	1227.152
2498.893694	1230.552
2502.635178	1224.165
2506.374882	1229.211
2510.112807	1228.895
2513.848954	1229.788
2517.583326	1222.832
2521.315923	1235.553
2525.046746	1239.557
2528.775797	1230.336
2532.503077	1236.457
2536.228588	1229.444
2539.952330	1223.183
2543.674305	1231.349
2547.394515	1236.560
2551.112960	1221.242
2554.829643	1225.216
2558.544563	1222.235
2562.257723	1217.348
2565.969123	1221.833
2569.678766	1215.298
2573.386652	1213.948
2577.092783	1218.470
2580.797160	1218.311
2584.499784	1219.638
2588.200656	1222.375
2591.899779	1221.021
2595.597152	1219.369
2599.292778	1229.018
2602.986657	1229.887
2606.678791	1234.978
2610.369182	1220.038
2614.057830	1212.529
2617.744737	1230.667
2621.429904	1234.436
2625.113332	1223.835
2628.795022	1222.181
2632.474977	1225.509
2636.153196	1217.401
2639.829682	1226.971
2643.504436	1224.151
2647.177458	1216.777
2650.848751	1216.666
2654.518315	1223.583
2658.186152	1225.847
2661.852262	1219.265
2665.516648	1219.390
2669.179310	1221.848
2672.840250	1226.181
2676.499469	1220.108
2680.156968	1223.553
2683.812749	1217.792
2687.466812	1221.660
2691.119160	1214.658
2694.769792	1229.744
2698.418711	1229.692
2702.065918	1227.196
2705.711413	1228.760
2709.355199	1230.357
2712.997276	1223.391
2716.637646	1222.191
2720.276309	1218.188
2723.913268	1214.732
2727.548523	1218.194
2731.182076	1219.190
2734.813928	1222.835
2738.444079	1217.761
2742.072532	1220.361
2745.699288	1218.736
2749.324347	1227.960
2752.947711	1234.882
2756.569381	1239.196
2760.189359	1232.035
2763.807645	1239.073
2767.424242	1236.568
2771.039149	1225.675
2774.652369	1237.340
2778.263902	1226.683
2781.873749	1230.691
2785.481913	1234.274
2789.088394	1225.197
2792.693193	1222.984
2796.296312	1219.668
2799.897752	1227.983
2803.497514	1216.700
2807.095598	1223.341
2810.692008	1218.203
2814.286743	1209.840
2817.879804	1217.022
2821.471194	1219.281
2825.060913	1226.614
2828.648962	1215.680
2832.235343	1226.411
2835.820057	1220.296
2839.403104	1220.455
2842.984487	1227.642
2846.564206	1236.727
2850.142263	1231.829
2853.718659	1237.131
2857.293394	1243.784
2860.866471	1233.214
2864.437890	1236.930
2868.007653	1244.440
2871.575760	1244.690
2875.142213	1236.726
2878.707013	1239.932
2882.270162	1242.177
2885.831660	1242.043
2889.391508	1256.557
2892.949708	1256.300
2896.506261	1244.002
2900.061169	1260.238
2903.614431	1255.182
2907.166050	1253.509
2910.716027	1261.257
2914.264362	1249.876
2917.811058	1258.629
2921.356115	1255.665
2924.899533	1254.392
2928.441316	1252.381
2931.981463	1260.490
2935.519976	1254.457
2939.056856	1265.372
2942.592103	1261.530
2946.125721	1265.166
2949.657708	1276.231
2953.188067	1262.828
2956.716799	1265.858
2960.243905	1267.366
2963.769386	1269.104
2967.293243	1267.988
2970.815478	1263.163
2974.336091	1268.965
2977.855083	1291.819
2981.372457	1283.993
2984.888212	1290.945
2988.402350	1289.348
2991.914873	1282.626
2995.425781	1285.879
2998.935075	1284.432
3002.442758	1276.906
3005.948829	1288.243
3009.453289	1291.516
3012.956141	1285.367
3016.457386	1284.296
3019.957023	1278.420
3023.455055	1285.387
3026.951483	1282.169
3030.446307	1280.335
3033.939529	1283.147
3037.431150	1285.804
3040.921171	1292.549
3044.409594	1288.194
3047.896419	1294.893
3051.381647	1281.184
3054.865280	1296.527
3058.347319	1292.137
3061.827764	1299.309
3065.306618	1291.404
3068.783880	1320.157
3072.259553	1336.355
3075.733637	1353.204
3079.206134	1367.330
3082.677044	1363.730
3086.146369	1367.427
3089.614109	1372.426
3093.080267	1348.899
3096.544842	1340.026
3100.007837	1331.810
3103.469252	1320.448
3106.929088	1319.947
3110.387346	1311.036
3113.844028	1306.881
3117.299135	1309.072
3120.752668	1299.320
3124.204627	1296.172
3127.655014	1309.633
3131.103831	1308.485
3134.551077	1304.277
3137.996755	1310.139
3141.440865	1322.801
3144.883408	1297.364
3148.324386	1304.163
3151.763800	1314.907
3155.201650	1311.029
3158.637939	1316.561
3162.072666	1318.302
3165.505833	1324.344
3168.937441	1326.140
3172.367491	1329.065
3175.795985	1329.050
3179.222923	1321.429
3182.648306	1326.376
3186.072136	1330.855
3189.494413	1332.642
3192.915140	1319.504
3196.334315	1325.954
3199.751942	1337.026
3203.168021	1339.589
3206.582552	1339.921
3209.995538	1348.667
3213.406979	1347.527
3216.816876	1355.640
3220.225230	1350.879
3223.632043	1359.528
3227.037315	1356.750
3230.441048	1367.502
3233.843242	1363.062
3237.243899	1368.916
3240.643020	1379.889
3244.040605	1377.758
3247.436656	1376.358
3250.831175	1381.065
3254.224161	1384.878
3257.615616	1386.925
3261.005542	1374.050
3264.393938	1378.116
3267.780807	1379.565
3271.166149	1389.816
3274.549966	1382.358
3277.932258	1385.928
3281.313026	1395.743
3284.692272	1393.590
3288.069997	1401.064
3291.446201	1398.119
3294.820886	1419.455
3298.194053	1411.539
3301.565702	1416.767
3304.935836	1428.917
3308.304454	1434.700
3311.671558	1431.556
3315.037150	1435.407
3318.401229	1449.525
3321.763798	1441.158
3325.124857	1445.684
3328.484407	1446.232
3331.842449	1460.647
3335.198985	1465.714
3338.554015	1457.665
3341.907540	1466.639
3345.259562	1478.031
3348.610081	1466.996
3351.959099	1482.635
3355.306616	1485.517
3358.652635	1485.191
3361.997154	1494.853
3365.340177	1504.133
3368.681703	1502.932
3372.021734	1511.234
3375.360271	1521.867
3378.697315	1530.452
3382.032866	1537.123
3385.366927	1537.784
3388.699497	1552.717
3392.030579	1558.457
3395.360172	1552.220
3398.688279	1566.865
3402.014899	1568.654
3405.340035	1577.289
3408.663687	1574.509
3411.985856	1572.596
3415.306543	1582.714
3418.625750	1587.440
3421.943477	1586.515
3425.259725	1586.135
3428.574496	1600.754
3431.887789	1608.564
3435.199608	1606.562
3438.509951	1612.594
3441.818821	1616.697
3445.126219	1627.535
3448.432145	1630.383
3451.736600	1634.800
3455.039586	1650.123
3458.341104	1653.498
3461.641154	1666.725
3464.939738	1686.675
3468.236856	1690.338
3471.532510	1689.424
3474.826700	1703.079
3478.119429	1699.398
3481.410696	1699.922
3484.700502	1710.536
3487.988849	1713.744
3491.275739	1730.532
3494.561170	1715.509
3497.845146	1729.649
3501.127666	1741.958
3504.408732	1729.744
3507.688345	1752.599
3510.966506	1764.132
3514.243216	1773.803
3517.518475	1759.392
3520.792285	1789.207
3524.064647	1794.284
3527.335562	1793.309
3530.605031	1822.140
3533.873055	1821.508
3537.139635	1829.555
3540.404771	1822.216
3543.668466	1843.908
3546.930719	1849.669
3550.191533	1858.178
3553.450907	1866.265
3556.708843	1857.271
3559.965343	1847.724
3563.220406	1868.849
3566.474034	1860.756
3569.726228	1881.152
3572.976989	1857.427
3576.226318	1865.378
3579.474216	1859.254
3582.720685	1858.136
3585.965724	1860.068
3589.209335	1855.540
3592.451519	1855.072
3595.692277	1841.394
3598.931610	1837.844
3602.169519	1817.765
3605.406006	1807.474
3608.641070	1800.400
3611.874713	1792.446
3615.106936	1770.158
3618.337740	1759.670
3621.567127	1721.859
3624.795096	1699.042
3628.021649	1691.444
3631.246787	1660.599
3634.470512	1620.445
3637.692823	1607.462
3640.913722	1576.421
3644.133211	1542.046
3647.351289	1520.471
3650.567958	1489.876
3653.783220	1456.072
3656.997074	1426.863
3660.209522	1410.213
3663.420566	1387.745
3666.630205	1357.754
3669.838441	1335.795
3673.045276	1323.019
3676.250709	1300.629
3679.454742	1283.278
3682.657376	1273.173
3685.858612	1263.753
3689.058452	1233.015
3692.256895	1231.681
3695.453943	1214.790
3698.649597	1214.862
3701.843858	1200.244
3705.036727	1199.869
3708.228204	1199.988
3711.418292	1182.593
3714.606991	1174.183
3717.794301	1178.418
3720.980225	1167.271
3724.164762	1160.930
3727.347915	1154.632
3730.529683	1151.942
3733.710068	1146.113
3736.889071	1149.958
3740.066693	1156.857
3743.242934	1145.533
3746.417797	1145.474
3749.591281	1144.562
3752.763389	1140.387
3755.934120	1141.886
3759.103476	1150.650
3762.271457	1136.282
3765.438066	1139.661
3768.603302	1139.062
3771.767167	1143.106
3774.929662	1139.273
3778.090788	1139.708
3781.250546	1147.735
3784.408936	1140.714
3787.565960	1139.506
3790.721619	1138.188
3793.875914	1130.682
3797.028845	1133.219
3800.180414	1139.721
3803.330622	1136.906
3806.479470	1130.968
3809.626958	1133.885
3812.773088	1136.852
3815.917861	1126.123
3819.061278	1131.593
3822.203339	1138.519
3825.344046	1128.626
3828.483400	1131.641
3831.621401	1128.766
3834.758051	1132.257
3837.893351	1131.403
3841.027301	1134.379
3844.159903	1127.925
3847.291158	1129.057
3850.421067	1129.941
3853.549630	1133.315
3856.676848	1140.606
3859.802724	1130.985
3862.927257	1139.494
3866.050448	1128.451
3869.172300	1133.561
3872.292812	1131.551
3875.411985	1139.276
3878.529822	1133.893
3881.646321	1132.410
3884.761486	1129.078
3887.875316	1129.125
3890.987813	1131.586
3894.098977	1126.759
3897.208810	1130.141
3900.317313	1135.115
3903.424486	1126.161
3906.530331	1123.435
3909.634848	1132.163
3912.738040	1128.120
3915.839905	1125.982
3918.940447	1131.648
3922.039665	1133.520
3925.137560	1133.353
3928.234135	1135.769
3931.329389	1136.884
3934.423323	1135.041
3937.515939	1134.576
3940.607238	1134.740
3943.697221	1135.930
3946.785888	1136.292
3949.873241	1136.696
3952.959280	1133.866
3956.044007	1134.685
3959.127423	1134.355
3962.209528	1131.237
3965.290325	1126.934
3968.369812	1132.143
3971.447993	1126.697
3974.524867	1136.518
3977.600436	1138.245
3980.674701	1131.113
3983.747662	1128.770
3986.819322	1135.385
3989.889680	1131.047
3992.958737	1137.624
3996.026496	1138.021
3999.092956	1136.488
4002.158119	1137.038
4005.221986	1141.312
4008.284558	1132.892
4011.345835	1136.779
4014.405820	1141.503
4017.464512	1143.120
4020.521913	1143.573
4023.578024	1141.154
4026.632846	1139.797
4029.686380	1149.583
4032.738627	1143.588
4035.789588	1150.046
4038.839264	1146.710
4041.887656	1135.872
4044.934765	1146.411
4047.980592	1136.411
4051.025138	1139.974
4054.068404	1150.909
4057.110391	1144.122
4060.151101	1147.376
4063.190533	1143.494
4066.228690	1159.137
4069.265572	1149.568
4072.301180	1155.729
4075.335516	1151.896
4078.368579	1159.147
4081.400373	1160.967
4084.430896	1167.273
4087.460151	1168.944
4090.488138	1169.970
4093.514859	1170.342
4096.540314	1181.750
"""


def _use_example4a_settings():
    """Example 4a's settings for its glass: basalt windows with mid 2 at 770-810, degree 4, H2O lower 2500-2750."""
    ss.h2_preset = "Basalt (Schiavi et al. 2018)"
    _apply_sil_preset()
    ss.h2_m2_lo, ss.h2_m2_hi = 770.0, 810.0
    ss.h2_npoly_sil = 4
    ss.h2_wl_lo, ss.h2_wl_hi = 2500.0, 2750.0
    ss.h2_wu_lo, ss.h2_wu_hi = 3750.0, 4100.0
    ss.h2_npoly_w = 3


def _sil_preset_values(name):
    cfg = getattr(pf, SIL_PRESETS[name])()
    return {f: getattr(cfg, f) for f in ("lower_range_sil", "mid_range1_sil", "mid_range2_sil", "upper_range_sil",
                                         "N_poly_sil", "sigma_sil")}


def _apply_sil_preset():
    v = _sil_preset_values(ss.h2_preset)
    for _, key, field in SIL_WINDOWS:
        lo, hi = v[field]
        if np.isfinite(lo) and np.isfinite(hi):
            ss[key + "_lo"], ss[key + "_hi"] = float(lo), float(hi)
    ss.h2_use_m2 = bool(np.all(np.isfinite(v["mid_range2_sil"])))
    ss.h2_npoly_sil = int(v["N_poly_sil"])
    ss.h2_sigma_sil = float(v["sigma_sil"])


def _h2o_files():
    """Spectra for this page: uploaded here, or the ones loaded under Data. Returns (folder, files, filetype)."""
    opts = ["Upload spectra", "Example 4a glass"] + (["Spectra loaded under Data"] if ss.get("files") else [])
    src = st.radio("Spectra", opts, horizontal=True, key="h2_src")
    if src == "Example 4a glass":
        folder = workspace() / "H2O_example"
        folder.mkdir(exist_ok=True)
        f = folder / H2O_EXAMPLE_NAME
        if not f.exists():
            f.write_text(H2O_EXAMPLE_TXT)
        st.button("Use Example 4a's settings", key="h2_ex4a", on_click=_use_example4a_settings,
                  help="Basalt windows with the second middle window at 770–810 cm⁻¹ and a degree-4 polynomial; "
                       "H₂O lower background 2500–2750 cm⁻¹. Gives H₂O / HW = 1.036, as in the notebook.")
        return str(folder), [H2O_EXAMPLE_NAME], "headless_txt"
    if src == "Upload spectra":
        folder = workspace() / "H2O"
        folder.mkdir(exist_ok=True)
        ups = st.file_uploader("Glass spectra (.txt or .csv; covering ~200–4200 cm⁻¹)", type=["txt", "csv"],
                               accept_multiple_files=True, key="h2_up")
        names = []
        for u in ups or []:
            target = folder / Path(u.name).name
            data = u.getvalue()
            if not target.exists() or target.read_bytes() != data:
                target.write_bytes(data)
            names.append(target.name)
        for old in folder.iterdir():  # files removed from the uploader
            if old.is_file() and old.name not in names:
                old.unlink()
        files = sorted(names)
        found = {detect_filetype(str(folder / f)) for f in files[:10]} - {None}
        guess = found.pop() if len(found) == 1 else "headless_txt"
        ft = st.selectbox("File type", FILETYPES, index=FILETYPES.index(guess), key=f"h2_ft_{guess}",
                          help=FILETYPE_HELP)
        return str(folder), files, ft
    s = settings()
    c1, c2 = st.columns(2)
    inc = c1.text_input("File names contain", "", key="h2_inc")
    exc = c2.text_input("But not", "Ne, NE, nodiad", key="h2_exc")
    return spectra_path(), select_names(ss.files, inc, exc), s["filetype"]


def _h2o_fit(path, fname, filetype, sil_kw, fit_sil, ex_sil, wat_kw, ex_wat, plot):
    xy = pf.get_data(path=path, filename=fname, filetype=filetype)
    xy = np.asarray(xy, float)
    sil_cfg = pf.sil_bck_pos_Schiavi_basalt(**sil_kw)
    df_sil, f1, _ = call(pf.fit_area_for_silicate_region, _dpi=70, path=path, filename=fname, Spectra=xy,
                         config1=sil_cfg, exclude_range1_sil=ex_sil[0] if ex_sil else None,
                         exclude_range2_sil=ex_sil[1] if len(ex_sil) > 1 else None, plot_figure=plot,
                         fit_sil=fit_sil, dpi=60)
    wat_cfg = pf.water_bck_pos(**wat_kw)
    df_w, f2, _ = call(pf.fit_area_for_water_region, _dpi=70, path=path, filename=fname, Spectra=xy,
                       config1=wat_cfg, exclude_range1_water=ex_wat[0] if ex_wat else None,
                       exclude_range2_water=ex_wat[1] if len(ex_wat) > 1 else None, plot_figure=plot, dpi=60)
    combo = pf.stitch_dataframes_together(df_sil=df_sil, df_water=df_w, MI_file=fname)
    combo["HW_to_LW_ratio_Trapezoid"] = combo["HW_Silicate_Trapezoid_Area"] / combo["LW_Silicate_Trapezoid_Area"]
    combo["HW_to_LW_ratio_Simpson"] = combo["HW_Silicate_Simpson_Area"] / combo["LW_Silicate_Simpson_Area"]
    return combo, f1 + f2, xy


def page_h2o(name):
    st.header(name)
    st.caption("H₂O in glasses and melt inclusions from Raman: the area under the H₂O peak relative to the "
               "silicate peaks, with DiadFit (Example 4a). Calibrate the ratio against standards to get H₂O in wt%.")
    globals()[H2O_PAGES[name]]()


def h2o_areas():
    ss.setdefault("h2_preset", list(SIL_PRESETS)[0])
    if "h2_lo_lo" not in ss:
        _apply_sil_preset()
    left, right = st.columns([1, 1.5], gap="large")
    with left:
        path, files, ft = _h2o_files()
        if not files:
            st.info("Upload one or more glass spectra to start.")
            return
        st.caption(f"{len(files)} spectra.")
        st.subheader("Silicate region")
        st.selectbox("Starting windows", list(SIL_PRESETS), key="h2_preset", on_change=_apply_sil_preset,
                     help="Background windows for the silicate region from Schiavi et al. (2018), as stored in "
                          "DiadFit. Choosing one resets the windows below.")
        use_m2 = st.checkbox("Use the second middle window", key="h2_use_m2",
                             help="Without it, HW runs from the first middle window to the high window and there is "
                                  "no MW area (as in DiadFit's basanite settings).")
        sil_kw = {}
        for label, key, field in SIL_WINDOWS:
            if field == "mid_range2_sil" and not use_m2:
                sil_kw[field] = (np.nan, np.nan)
                continue
            sil_kw[field] = pair(f"{label} background (cm⁻¹)", (ss[key + "_lo"], ss[key + "_hi"]), key)
        a, b, c = st.columns(3)
        sil_kw["N_poly_sil"] = int(a.number_input("Polynomial degree", min_value=1, max_value=8, key="h2_npoly_sil"))
        sil_kw["sigma_sil"] = float(b.number_input("Outlier σ", min_value=0.5, step=0.5, key="h2_sigma_sil",
                                                   help="Background points further than this many σ from the "
                                                        "others are ignored."))
        fit_sil = c.selectbox("Background", ["poly", "spline"], key="h2_fit_sil",
                              format_func={"poly": "Polynomial", "spline": "Spline"}.get)
        ex_sil = parse_ranges(st.text_input("Exclude ranges (cm⁻¹)", "", key="h2_ex_sil",
                                            help="E.g. a host olivine peak or a spike: 820-860"))
        st.caption("LW = low window to mid 1; HW = mid 2 (or mid 1) to high window; MW = between the middle "
                   "windows. These follow from the background windows.")
        st.subheader("H₂O region")
        wat_kw = dict(lower_bck_water=pair("Lower background (cm⁻¹)", (2750, 3100), "h2_wl"),
                      upper_bck_water=pair("Upper background (cm⁻¹)", (3750, 4100), "h2_wu"))
        a, b = st.columns(2)
        ss.setdefault("h2_npoly_w", 3)
        wat_kw["N_poly_water"] = int(a.number_input("Polynomial degree", min_value=1, max_value=8,
                                                    key="h2_npoly_w"))
        wat_kw["fit_water"] = b.selectbox("Background", ["poly", "spline"], key="h2_fit_w",
                                          format_func={"poly": "Polynomial", "spline": "Spline"}.get)
        ex_wat = parse_ranges(st.text_input("Exclude ranges (cm⁻¹)", "", key="h2_ex_w"))
    with right:
        st.subheader("1. Check a spectrum")
        ss.setdefault("h2_view", files[0])
        if ss.h2_view not in files:
            ss.h2_view = files[0]
        a, b, c = st.columns([1, 6, 1])
        i = files.index(ss.h2_view)
        a.button("◀", key="h2_prev", disabled=i == 0, on_click=lambda: ss.update(h2_view=files[i - 1]))
        b.selectbox("Spectrum", files, key="h2_view", label_visibility="collapsed")
        c.button("▶", key="h2_next", disabled=i == len(files) - 1, on_click=lambda: ss.update(h2_view=files[i + 1]))
        fname = ss.h2_view
        try:
            combo, figs, xy = _h2o_fit(path, fname, ft, sil_kw, fit_sil, ex_sil, wat_kw, ex_wat, plot=True)
        except Exception as e:
            st.error(f"Could not fit {fname}: {type(e).__name__}: {e}. Check the file type and that the spectrum "
                     "covers both regions.")
            combo, figs, xy = None, [], None
        if combo is not None:
            r = combo.iloc[0]
            m = st.columns(3)
            m[0].metric("H₂O / HW silicate", f"{r['Water_to_HW_ratio_Trapezoid']:.3f}")
            m[1].metric("H₂O / total silicate", f"{r['Water_to_Total_Silicate_ratio_Trapezoid']:.3f}")
            m[2].metric("HW / LW", f"{r['HW_to_LW_ratio_Trapezoid']:.3f}")
            st.caption("Trapezoid-rule areas; Simpson's rule is in the table.")
        if xy is not None:
            with st.expander("Drag the background windows", expanded=True):
                wins = {lab: (key, (ss[key + "_lo"], ss[key + "_hi"])) for lab, key, f in SIL_WINDOWS
                        if not (f == "mid_range2_sil" and not use_m2)}
                window_picker(xy, wins, "h2_pick_sil", x_range=(150, 1450))
                window_picker(xy, {"Lower": ("h2_wl", (2750, 3100)), "Upper": ("h2_wu", (3750, 4100))},
                              "h2_pick_w", x_range=(2300, 4300))
        if figs:
            show_figs(figs)
        st.subheader("2. Fit and keep")
        a, b = st.columns(2)
        save_one = a.button(f"Keep this fit of {fname}", key="h2_keep", disabled=combo is None,
                            help="Saves this spectrum's result with the current settings, so you can adjust each "
                                 "spectrum separately, as in Example 4a.")
        fit_all = b.button(f"Fit all {len(files)} spectra with these settings", type="primary", key="h2_all")
        keep_own = st.checkbox("When fitting all, keep fits I saved one at a time", value=True, key="h2_keepown")
    ss.setdefault("h2_res", {})
    ss.setdefault("h2_own", set())
    if save_one and combo is not None:
        ss.h2_res[fname] = combo
        ss.h2_own.add(fname)
    if fit_all:
        bad = []
        with right:
            bar = st.progress(0.0)
            for k, f in enumerate(files):
                bar.progress((k + 1) / len(files), text=f"{f} ({k + 1} of {len(files)})")
                if keep_own and f in ss.h2_own:
                    continue
                try:
                    ss.h2_res[f] = _h2o_fit(path, f, ft, sil_kw, fit_sil, ex_sil, wat_kw, ex_wat, plot=False)[0]
                    ss.h2_own.discard(f)
                except Exception as e:
                    bad.append(f"{f} ({type(e).__name__})")
            bar.empty()
            if bad:
                st.warning(f"Could not fit {len(bad)}: {', '.join(bad[:8])}{' ...' if len(bad) > 8 else ''}")
    res = {f: d for f, d in ss.h2_res.items() if f in files}
    if not res:
        return
    with right:
        st.subheader(f"3. Results ({len(res)} of {len(files)} spectra)")
        out = pd.concat(res.values(), ignore_index=True)
        out.insert(1, "Fitted", ["one at a time" if f in ss.h2_own else "all together" for f in out["MI filename"]])
        ycol = st.selectbox("Plot", ["Water_to_HW_ratio_Trapezoid", "Water_to_Total_Silicate_ratio_Trapezoid",
                                     "HW_to_LW_ratio_Trapezoid"], key="h2_plot",
                            format_func={"Water_to_HW_ratio_Trapezoid": "H₂O / HW silicate",
                                         "Water_to_Total_Silicate_ratio_Trapezoid": "H₂O / total silicate",
                                         "HW_to_LW_ratio_Trapezoid": "HW / LW"}.get)
        st.altair_chart(alt.Chart(out).mark_point(filled=True, size=70, stroke="black", strokeWidth=0.5).encode(
            x=alt.X("MI filename:N", title=None, sort=None, axis=alt.Axis(labelAngle=-45, labelLimit=160)),
            y=alt.Y(f"{ycol}:Q", scale=alt.Scale(zero=False)),
            color=alt.Color("Fitted:N", legend=alt.Legend(orient="top", title=None)),
            tooltip=["MI filename", alt.Tooltip(f"{ycol}:Q", format=".4f")]).properties(height=300),
            width="stretch")
        st.dataframe(out, hide_index=True)
        a, b = st.columns(2)
        a.download_button("Download (Excel)", to_excel({"H2O_Silicate_areas": out}),
                          file_name="H2O_Silicate_areas.xlsx", type="primary", key="h2_dl")
        if b.button("Clear results", key="h2_clear"):
            ss.h2_res, ss.h2_own = {}, set()
            st.rerun()


# %% ----------------------------------------------------------------
# layout

TOOL_SECTIONS = {"eos": "eos_page", "bub": "bub_page", "relax": "relax_page", "h2o": "h2o_page"}  # sidebar sections outside the fitting workflow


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
    st.title("FI re-equilibration")
    st.caption("Stretching of CO₂ fluid inclusions in olivine (RelaxiFI)")
    ss.setdefault("relax_page", None)
    if ss.relax_page is not None and ss.relax_page not in RELAX_PAGES:
        ss.relax_page = None
    st.radio("FI re-equilibration", list(RELAX_PAGES), key="relax_page", on_change=_open_tool, args=("relax",),
             index=None, label_visibility="collapsed")
    st.divider()
    st.title("H₂O in glasses")
    st.caption("H₂O and silicate Raman peak areas")
    ss.setdefault("h2o_page", None)
    if ss.h2o_page is not None and ss.h2o_page not in H2O_PAGES:
        ss.h2o_page = None
    st.radio("H₂O in glasses", list(H2O_PAGES), key="h2o_page", on_change=_open_tool, args=("h2o",),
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
elif ss.get("tool") == "relax" and ss.get("relax_page"):
    page_relax(ss.relax_page)
elif ss.get("tool") == "h2o" and ss.get("h2o_page"):
    page_h2o(ss.h2o_page)
else:
    {STEPS[0]: page_data, STEPS[1]: page_neon, STEPS[2]: page_classify, STEPS[3]: page_fit,
     STEPS[4]: page_secondary, STEP_COMBINE: page_combine, QUICK: page_quick}[page]()
