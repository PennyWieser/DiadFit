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
FILETYPES = ["headless_txt", "Witec_ASCII", "headless_csv", "head_csv"]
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
                                     help="headless_txt: two columns, no header (WITEC export).")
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
        st.success(f"Loaded {len(files)} spectra and {len(meta_files())} metadata files. Go to **{STEPS[1]}** in the sidebar.")
        if no_meta:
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
            c1, c2, c3 = st.columns(3)
            crr_kw = dict(dynfact=c1.number_input("Intensity factor, pass 1", value=0.001, step=0.0005,
                                                   format="%.4f", key="d_dyn1"),
                          dynfact_2=c2.number_input("Intensity factor, pass 2", value=0.001, step=0.0005,
                                                     format="%.4f", key="d_dyn2"),
                          n=int(c3.number_input("Neighbouring pixels", value=1, step=1, key="d_n")))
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

    left, right = st.columns([1, 1.6], gap="large")
    with left:
        st.subheader("Group settings")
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
                    st.markdown(f"<small>Drag the group's background windows (shown on {fnames[0]}); they apply "
                                "to all spectra in the group.</small>", unsafe_allow_html=True)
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
        st.caption("Uses the group settings on the left (and any background windows you have tweaked for "
                   "individual spectra). Run it again after changing the group settings.")
        if st.button(f"Fit all {len(grp)} {g.lower()} spectra", type="primary"):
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
            ss.fits[g] = pd.concat(rows).reset_index(drop=True) if rows else pd.DataFrame()
            ss[f"failed_{g}"] = failed
            ss.pop("final", None)
        if g not in ss.fits:
            st.info("Fit the group to see the results and step through the fits.")

        # Example: the first spectrum fitted with the current group settings, to tune them before fitting all
        row0 = grp.iloc[0]
        st.markdown(f"**Example fit: {row0['filename']}** (first spectrum, current group settings)")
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

    if g in ss.fits:
        review_fits(g, grp, fnames, cfg1, cfg2, id_cfg, own_bck, windows_of)

    left_over = [x for x in GROUPS if counts[x] and x not in ss.fits]
    if left_over:
        st.info(f"Still to fit: {', '.join(left_over)}. Then go to **{STEP_COMBINE}** "
                f"(or **{STEPS[4]}** first, for SO₂ or carbonate peaks).")
    else:
        st.success(f"All groups fitted. Next: **{STEP_COMBINE}**, or **{STEPS[4]}** for SO₂ or carbonate peaks.")


def review_fits(g, grp, fnames, cfg1, cfg2, id_cfg, own_bck, windows_of):
    """Results of the group fit, plus a viewer to step through the fits and tweak each spectrum's background."""
    res = ss.fits[g]
    st.divider()
    for msg in ss.get(f"failed_{g}", []):
        st.warning(f"Not fitted: {msg}")
    st.subheader(f"2. Results: {len(res)} fits ({g.lower()} group)")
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
                    ss.fits[g] = upd
                    ss.pop("final", None)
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
        st.button("Reset to group windows", key=f"f_{g}_reset", disabled=not own_bck(fname),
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
# layout

with st.sidebar:
    st.title("DiadFit")
    st.caption("Fermi diad fitting for WITEC Raman spectra")
    _clean_radio_state("page", STEPS)
    page = _clean_choice(st.radio("Step", STEPS, format_func=lambda p: f"{p} ✓" if done(p) else p, key="page"),
                         STEPS)
    st.divider()
    st.markdown("[Documentation](https://diadfit.readthedocs.io) · [GitHub](https://github.com/PennyWieser/DiadFit)")
    st.caption(f"DiadFit v{pf.__version__}. Please cite DiadFit (reference in the documentation) and the densimeter "
               "you use. Your files stay in this session only and are deleted when it ends.")

st.caption(f"DiadFit **v{pf.__version__}** · loaded from `{os.path.dirname(pf.__file__)}` · "
           f"Ne fit figures saved to disk: {'no' if NE_FIT_EXTRA else 'yes (older DiadFit, slower)'}")

{STEPS[0]: page_data, STEPS[1]: page_neon, STEPS[2]: page_classify, STEPS[3]: page_fit, STEPS[4]: page_secondary,
 STEP_COMBINE: page_combine}[page]()
