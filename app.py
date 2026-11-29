import io
import math
import json
import html
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
import streamlit.components.v1 as components

st.set_page_config(page_title="Research Heatmap Studio", page_icon="📊", layout="wide")

st.markdown("""
<style>
/* Research Heatmap Studio — restrained scientific UI */
.block-container {
    padding-top: 1.4rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}
[data-testid="stSidebar"] {
    border-right: 1px solid #e5e7eb;
}
[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.1rem;
}
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    letter-spacing: -0.01em;
}
[data-testid="stSidebar"] .stSelectbox,
[data-testid="stSidebar"] .stNumberInput,
[data-testid="stSidebar"] .stTextArea,
[data-testid="stSidebar"] .stFileUploader {
    margin-bottom: 0.35rem;
}
.stApp h1 {
    font-size: 2.05rem;
    letter-spacing: -0.035em;
    margin-bottom: 0.15rem;
}
[data-testid="stCaptionContainer"] {
    color: #667085;
}
div[data-testid="stExpander"] {
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    background: #ffffff;
}
div[data-testid="stAlert"] {
    border-radius: 9px;
}
/* Make the preview section read like a publication workspace. */
.preview-note {
    display: inline-block;
    padding: 5px 9px;
    border: 1px solid #e5e7eb;
    border-radius: 999px;
    background: #fafafa;
    color: #667085;
    font-size: 0.78rem;
}

/* High-contrast input editor: keep editable text readable on light cells. */
[data-testid="stDataEditor"] {
    border: 1px solid #d0d5dd !important;
    border-radius: 10px !important;
    overflow: hidden !important;
    background: #ffffff !important;
}
[data-testid="stDataEditor"] * {
    --gdg-text-dark: #1d2939 !important;
    --gdg-text-medium: #344054 !important;
}
[data-testid="stDataEditor"] input,
[data-testid="stDataEditor"] textarea {
    color: #1d2939 !important;
    -webkit-text-fill-color: #1d2939 !important;
    background-color: #ffffff !important;
}
[data-testid="stDataEditor"] [role="gridcell"] {
    color: #1d2939 !important;
}

/* Make the application hierarchy visibly cleaner. */
[data-testid="stSidebar"] {
    background: #f8fafc;
}
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    font-weight: 650;
    color: #101828;
}
[data-testid="stSidebar"] label {
    color: #344054;
}
[data-testid="stExpander"] summary {
    font-weight: 650 !important;
    color: #101828 !important;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Public demo data
# -----------------------------
PEARSON_SAMPLE = pd.DataFrame(
    [
        [1.00, 0.62, 0.55, -0.31, -0.48, 0.39],
        [0.62, 1.00, 0.86, 0.44, -0.59, 0.51],
        [0.55, 0.86, 1.00, 0.37, -0.63, 0.42],
        [-0.31, 0.44, 0.37, 1.00, -0.71, 0.66],
        [-0.48, -0.59, -0.63, -0.71, 1.00, -0.58],
        [0.39, 0.51, 0.42, 0.66, -0.58, 1.00],
    ],
    columns=["pH", "EC", "Salinity", "Turbidity", "DO", "BOD"],
    index=["pH", "EC", "Salinity", "Turbidity", "DO", "BOD"],
)

GENERAL_SAMPLE = pd.DataFrame(
    {
        "Group": ["Winter", "Pre-monsoon", "Monsoon", "Post-monsoon"],
        "Variable A": [24.8, 29.4, 27.2, 26.1],
        "Variable B": [7.8, 8.1, 7.6, 7.9],
        "Variable C": [28.4, 31.7, 22.6, 27.9],
        "Variable D": [14.2, 18.6, 31.4, 20.1],
        "Variable E": [6.8, 5.9, 6.4, 6.6],
        "Variable F": [0.42, 0.55, 0.71, 0.48],
        "Variable G": [0.08, 0.11, 0.16, 0.10],
    }
)

PALETTES = {
    "Viridis": "viridis",
    "Plasma": "plasma",
    "Inferno": "inferno",
    "Magma": "magma",
    "Cividis": "cividis",
    "Blue": "Blues",
    "Red": "Reds",
    "Green": "Greens",
    "Orange": "Oranges",
    "Purple": "Purples",
    "Red-White-Blue": "RdBu_r",
    "Brown-White-Blue": "BrBG",
    "Grayscale": "Greys",
}

def parse_text(text):
    text = text.strip()
    if not text:
        return None
    sep = "\t" if "\t" in text.splitlines()[0] else ","
    return pd.read_csv(io.StringIO(text), sep=sep)

def find_numeric_matrix(df):
    work = df.copy()
    if work.shape[1] >= 2:
        first = work.iloc[:, 0].astype(str)
        rest = work.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
        if len(first) == rest.shape[1] and first.str.strip().tolist() == [str(x).strip() for x in rest.columns]:
            mat = rest.copy()
            mat.index = first
            return mat
    numeric = work.apply(pd.to_numeric, errors="coerce")
    if numeric.shape[0] == numeric.shape[1] and numeric.notna().all().all():
        numeric.index = [str(x) for x in numeric.columns]
        return numeric
    return None

def looks_like_pearson(mat):
    if mat is None or mat.shape[0] < 3 or mat.shape[0] != mat.shape[1]:
        return False
    values = mat.to_numpy(dtype=float)
    return np.nanmin(values) >= -1 and np.nanmax(values) <= 1 and np.allclose(np.diag(values), 1.0, atol=1e-8)

def p_value_from_r(r, n):
    if not np.isfinite(r) or n < 3:
        return np.nan
    if abs(r) >= 1:
        return 0.0
    t = abs(r) * math.sqrt((n - 2) / (1 - r * r))
    return 2 * stats.t.sf(t, df=n - 2)

def significance_star(p, alpha):
    if not np.isfinite(p) or p >= alpha:
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    return "*"

def hex_from_cmap(cmap_name, value, vmin, vmax):
    """Return a heatmap colour without relying on Matplotlib colormap APIs."""
    palettes = {
        "viridis": ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"],
        "plasma": ["#0d0887", "#7e03a8", "#cc4778", "#f89540", "#f0f921"],
        "inferno": ["#000004", "#420a68", "#932667", "#dd513a", "#fba40a", "#fcffa4"],
        "magma": ["#000004", "#3b0f70", "#8c2981", "#de4968", "#fe9f6d", "#fcfdbf"],
        "cividis": ["#00204c", "#414d6b", "#777c78", "#b3a96b", "#fee838"],
        "blues": ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"],
        "reds": ["#fff5f0", "#fcbba1", "#fb6a4a", "#cb181d", "#67000d"],
        "greens": ["#f7fcf5", "#c7e9c0", "#74c476", "#238b45", "#00441b"],
        "oranges": ["#fff5eb", "#fdd0a2", "#fd8d3c", "#e6550d", "#7f2704"],
        "purples": ["#fcfbfd", "#dadaeb", "#9e9ac8", "#6a51a3", "#3f007d"],
        "rdbu_r": ["#b2182b", "#ef8a62", "#fddbc7", "#d1e5f0", "#67a9cf", "#2166ac"],
        "brbg": ["#8c510a", "#d8b365", "#f6e8c3", "#c7eae5", "#5ab4ac", "#01665e"],
        "greys": ["#ffffff", "#d9d9d9", "#969696", "#525252", "#000000"],
    }

    key = str(cmap_name).lower()
    stops = palettes.get(key, palettes["viridis"])

    try:
        t = (float(value) - float(vmin)) / (float(vmax) - float(vmin))
    except (ZeroDivisionError, ValueError, TypeError):
        t = 0.5

    t = max(0.0, min(1.0, t))
    scaled = t * (len(stops) - 1)
    idx = min(int(scaled), len(stops) - 2)
    frac = scaled - idx

    def rgb(hex_color):
        h = hex_color.lstrip("#")
        return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

    a = rgb(stops[idx])
    b = rgb(stops[idx + 1])
    r = round(a[0] + (b[0] - a[0]) * frac)
    g = round(a[1] + (b[1] - a[1]) * frac)
    bval = round(a[2] + (b[2] - a[2]) * frac)
    return f"#{r:02x}{g:02x}{bval:02x}"

def esc(s):
    return html.escape(str(s), quote=True)

def text_color_for_hex(hex_color):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i+2], 16) for i in (0, 2, 4))
    luminance = (0.2126*r + 0.7152*g + 0.0722*b) / 255.0
    return "#111111" if luminance > 0.58 else "#ffffff"



def build_svg(matrix, cmap_name, vmin, vmax, show_values, decimals, shape,
              annotation, n, alpha, diagonal, legend_gap=0.5, p_matrix=None,
              cell_width=62, cell_height=62, cell_gap=0, corner_radius=0):
    values = matrix.to_numpy(dtype=float)
    labels = [str(x) for x in matrix.columns]
    N = len(labels)

    cell_w = max(15.0, float(cell_width))
    cell_h = max(15.0, float(cell_height))
    gap_px = max(0, float(cell_gap))
    radius_px = max(0, float(corner_radius))

    # Parameter text is sized automatically from the available cell spacing.
    # No separate parameter-size control is needed; the interactive editor
    # still provides manual font-size, rotation and arrow-key movement.
    available_label_space = max(18.0, cell_w + gap_px * 0.85)
    estimated_widths = [max(1.0, len(str(x)) * 0.56) for x in labels]
    longest_label_chars = max(estimated_widths, default=1.0)
    auto_label_size = min(14.0, max(6.0, available_label_space / longest_label_chars))
    longest_px = longest_label_chars * auto_label_size

    # Reserve a real label band outside the heatmap so parameter text never
    # sits inside the cells.
    label_band = max(115.0, longest_px + 24.0)
    left = label_band if shape != "upper" else 115.0
    top = 125.0
    right = label_band if shape == "upper" else 145.0
    bottom = 100.0
    grid_w = N * cell_w + max(0, N - 1) * gap_px
    grid_h = N * cell_h + max(0, N - 1) * gap_px
    width = left + grid_w + right
    height = top + grid_h + bottom

    parts = [
        f'<svg id="heatmapSvg" xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" data-width="{width}" data-height="{height}">',
        '<rect width="100%" height="100%" fill="white" id="background"/>',
        '<g id="heatmapLayer">'
    ]

    for i in range(N):
        for j in range(N):
            masked = (shape == "upper" and i > j) or (shape == "lower" and i < j)
            if not diagonal and i == j:
                masked = True
            if masked:
                continue

            val = values[i, j]
            if not np.isfinite(val):
                continue

            fill = hex_from_cmap(cmap_name, float(val), vmin, vmax)
            x = left + j * (cell_w + gap_px)
            y = top + i * (cell_h + gap_px)

            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" rx="{min(radius_px, cell_w/2, cell_h/2)}" ry="{min(radius_px, cell_w/2, cell_h/2)}" fill="{fill}" '
                f'stroke="#ffffff" stroke-width="1"/>'
            )

            if show_values:
                p = None
                if annotation in ("p-value only", "r-value with stars", "p-value with stars"):
                    if p_matrix is not None:
                        p = float(p_matrix.iloc[i, j])
                    elif n:
                        p = p_value_from_r(val, n)

                if annotation == "r-value only":
                    label = f"{val:.{decimals}f}"
                elif annotation == "p-value only":
                    label = f"{p:.3g}" if p is not None else ""
                elif annotation == "r-value with stars":
                    label = f"{val:.{decimals}f}{significance_star(p, alpha) if p is not None else ''}"
                elif annotation == "p-value with stars":
                    label = f"{p:.3g}{significance_star(p, alpha) if p is not None else ''}" if p is not None else ""
                else:
                    label = f"{val:.{decimals}f}"
                parts.append(
                    f'<text x="{x + cell_w/2}" y="{y + cell_h/2 + 5}" text-anchor="middle" '
                    f'font-family="Arial" font-size="13" fill="{text_color_for_hex(fill)}">'
                    f'{esc(label)}</text>'
                )

    parts.append("</g>")

    # Initial label placement follows the displayed triangle.
    if shape == "upper":
        column_y = top - 18
        row_x = left + grid_w + 18
    elif shape == "lower":
        column_y = top + grid_h + 18
        row_x = left - 18
    else:
        column_y = top - 18
        row_x = left - 18

    if shape == "upper":
        row_x = left + grid_w + 18
    else:
        row_x = left - 18

    # Each parameter is an individual editable object.
    parts.append('<g id="columnGroup" data-group-container="column">')
    for j, label in enumerate(labels):
        x = left + j * (cell_w + gap_px) + cell_w / 2
        parts.append(
            f'<g class="editable-item label-item" data-kind="column-label" data-group="column" '
            f'data-index="{j}" transform="translate({x},{column_y})">'
            f'<rect class="selectionBox" x="-38" y="-18" width="76" height="28" rx="3" fill="transparent"/>'
            f'<text text-anchor="middle" dominant-baseline="middle" class="labelText" font-size="{auto_label_size:.1f}px">{esc(label)}</text>'
            f'</g>'
        )
    parts.append("</g>")

    parts.append('<g id="rowGroup" data-group-container="row">')
    for i, label in enumerate(labels):
        y = top + i * (cell_h + gap_px) + cell_h / 2 + 5
        parts.append(
            f'<g class="editable-item label-item" data-kind="row-label" data-group="row" '
            f'data-index="{i}" transform="translate({row_x},{y})">'
            f'<rect class="selectionBox" x="-72" y="-18" width="76" height="28" rx="3" fill="transparent"/>'
            f'<text text-anchor="end" dominant-baseline="middle" class="labelText" font-size="{auto_label_size:.1f}px">{esc(label)}</text>'
            f'</g>'
        )
    parts.append("</g>")

    parts.append(
        f'<g id="titleGroup" class="editable-item" data-kind="title" transform="translate({width/2},45)">'
        f'<rect class="selectionBox" x="-130" y="-22" width="260" height="32" rx="3" fill="transparent"/>'
        f'<text text-anchor="middle" dominant-baseline="middle" class="titleText">Correlation Heatmap</text></g>'
    )

    # Legend: gradient plus automatically generated ticks at the requested gap.
    lx = left + grid_w + 25
    ly = top
    lh = max(180, N * 40)

    try:
        gap = abs(float(legend_gap))
    except Exception:
        gap = 0.5
    if gap <= 0:
        gap = 0.5

    tick_values = []
    v = float(vmin)
    # Include min, regular gap steps, and max. This keeps endpoints visible even
    # when the gap does not divide the range exactly.
    tick_values.append(v)
    guard = 0
    while v + gap < float(vmax) - 1e-10 and guard < 100:
        v += gap
        tick_values.append(v)
        guard += 1
    if abs(tick_values[-1] - float(vmax)) > 1e-10:
        tick_values.append(float(vmax))

    parts.append(
        '<g id="legendGroup" class="editable-item" data-kind="legend" '
        'transform="translate(0,0)">'
    )

    for k in range(90):
        frac = k / 89
        value = vmax - frac * (vmax - vmin)
        y = ly + frac * lh
        fill = hex_from_cmap(cmap_name, float(value), vmin, vmax)
        parts.append(
            f'<rect x="{lx}" y="{y}" width="16" height="{lh/89 + 1}" fill="{fill}"/>'
        )

    for value in reversed(tick_values):
        frac = (vmax - value) / (vmax - vmin) if vmax != vmin else 0
        y = ly + frac * lh
        parts.append(
            f'<line x1="{lx+16}" y1="{y}" x2="{lx+21}" y2="{y}" '
            f'stroke="#111" stroke-width="1"/>'
            f'<text x="{lx+28}" y="{y+4}" class="legendText">{value:g}</text>'
        )

    parts.append("</g>")
    parts.append("</svg>")
    return "".join(parts)


def editor_html(svg):
    return f"""
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:Inter,Segoe UI,Arial,sans-serif; background:#f7f8fa; color:#1f2937; }}
#toolbar {{
  position:sticky; top:0; z-index:20; background:rgba(255,255,255,.97);
  border-bottom:1px solid #e5e7eb; box-shadow:0 2px 10px rgba(16,24,40,.05);
  padding:10px 12px; display:flex; flex-wrap:wrap; gap:7px; align-items:center;
}}
button, select, input {{
  height:31px; border:1px solid #d0d5dd; border-radius:6px; background:#fff;
  padding:4px 9px; font-size:12px; color:#344054;
}}
button {{ cursor:pointer; font-weight:500; }}
button:hover {{ background:#f2f4f7; border-color:#98a2b3; }}
button:active {{ background:#eaecf0; }}
.active {{ background:#eaf2ff !important; border-color:#84adff !important; color:#155eef !important; }}
.sep {{ width:1px; height:22px; background:#d0d5dd; margin:0 3px; }}
#canvasWrap {{ padding:22px; overflow:auto; min-height:620px; background:#f2f4f7; }}
#canvas {{ position:relative; display:inline-block; background:#fff; border:1px solid #e4e7ec;
  border-radius:8px; box-shadow:0 6px 22px rgba(16,24,40,.09); }}
svg {{ display:block; }}
.editable-item {{ cursor:move; }}
.selected .selectionBox {{
  fill:rgba(22,131,255,.08); stroke:#1683ff; stroke-width:1.5; stroke-dasharray:4 3;
}}
.labelText {{ fill:#111; }}
.titleText {{ fill:#111; }}
.legendText {{ fill:#111; }}
.editable-item text {{ font-family:Arial; font-size:14px; }}
#status {{ font-size:11px; color:#667085; margin-left:auto; padding-left:8px; }}
#inlineEditor {{
  position:absolute; display:none; z-index:100; border:1px solid #1683ff;
  outline:none; padding:2px 4px; font:14px Arial; background:white;
}}
.help {{ font-size:11px; color:#667085; padding:5px 9px; }}
</style>
</head>
<body>
<div id="toolbar">
  <button id="addText">+ Text Box</button>
  <label>Font <select id="font">
    <option>Arial</option><option>Times New Roman</option><option>Georgia</option>
    <option>Calibri</option><option>Helvetica</option><option>Verdana</option>
  </select></label>
  <label>Size <select id="size">
    <option>8</option><option>9</option><option>10</option><option>11</option>
    <option>12</option><option selected>14</option><option>16</option><option>18</option>
    <option>20</option><option>22</option><option>24</option><option>28</option>
    <option>32</option><option>36</option>
  </select></label>
  <button id="bold"><b>B</b></button>
  <button id="italic"><i>I</i></button>
  <button id="underline"><u>U</u></button>
  <label>Rotation <input id="rotation" type="number" value="0" step="5" style="width:60px">°</label>
  <button id="delete">Delete</button>
  <div class="sep"></div>
  <button id="exportSvg">Export SVG</button>
  <button id="exportPng">Export PNG</button>
  <span id="status">Click a parameter to select its whole group; use arrow keys to move the group.</span>
</div>
<div id="canvasWrap">
  <div id="canvas">{svg}<input id="inlineEditor" type="text"></div>
</div>

<script>
const svg = document.getElementById('heatmapSvg');
const canvas = document.getElementById('canvas');
const inlineEditor = document.getElementById('inlineEditor');
let selected = null;
let groupSelected = false;
let dragging = false;
let start = null;

function allEditable() {{ return [...svg.querySelectorAll('.editable-item')]; }}

function clearSelection() {{
  svg.querySelectorAll('.selected').forEach(x => x.classList.remove('selected'));
  selected = null;
  groupSelected = false;
}}

function selectedText() {{
  return selected ? selected.querySelector('text') : null;
}}

function getRotation(el) {{
  const tr = el.getAttribute('transform') || '';
  const m = tr.match(/rotate\\(([-0-9.]+)/);
  return m ? parseFloat(m[1]) : 0;
}}

function getTranslate(el) {{
  const tr = el.getAttribute('transform') || '';
  const m = tr.match(/translate\\(([-0-9.]+),\\s*([-0-9.]+)\\)/);
  return m ? [parseFloat(m[1]), parseFloat(m[2])] : [0,0];
}}

function setTransform(el, x, y, rot) {{
  el.setAttribute('transform', `translate(${{x}},${{y}}) rotate(${{rot}})`);
}}

function groupMembers(el) {{
  if (!el || !el.dataset.group) return [el];
  return [...svg.querySelectorAll(`.label-item[data-group="${{el.dataset.group}}"]`)];
}}

function selectElement(el, individual=false) {{
  clearSelection();
  selected = el;
  groupSelected = !!(el.dataset.group && !individual);

  if (groupSelected) {{
    groupMembers(el).forEach(m => m.classList.add('selected'));
  }} else {{
    el.classList.add('selected');
  }}

  const text = selectedText();
  if (text) {{
    const cs = window.getComputedStyle(text);
    const font = text.style.fontFamily || text.getAttribute('font-family') || cs.fontFamily || 'Arial';
    const size = parseInt(text.style.fontSize || text.getAttribute('font-size') || cs.fontSize || '14');
    document.getElementById('font').value = font;
    document.getElementById('size').value = String(size);
    document.getElementById('bold').classList.toggle('active', (text.getAttribute('font-weight') || 'normal') === 'bold');
    document.getElementById('italic').classList.toggle('active', (text.getAttribute('font-style') || 'normal') === 'italic');
    document.getElementById('underline').classList.toggle('active', (text.getAttribute('text-decoration') || 'none') === 'underline');
  }}

  document.getElementById('rotation').value = getRotation(selected);
  const kind = selected.dataset.kind || 'text';
  document.getElementById('status').textContent = groupSelected
    ? `Selected whole ${{selected.dataset.group}} label group. Click one parameter again to edit only that parameter.`
    : `Selected ${{kind}} individually. Arrow keys move it; Shift + arrow moves 10 px.`;
}}

function svgPoint(e) {{
  const pt = svg.createSVGPoint();
  pt.x = e.clientX; pt.y = e.clientY;
  return pt.matrixTransform(svg.getScreenCTM().inverse());
}}

function startDrag(el, e) {{
  dragging = true;
  const p = svgPoint(e);
  const targets = groupSelected ? groupMembers(el) : [el];
  start = {{
    p,
    bases: targets.map(m => [m, ...getTranslate(m)])
  }};
  el.setPointerCapture?.(e.pointerId);
}}

function dragElement(el, e) {{
  if (!dragging || selected !== el) return;
  const p = svgPoint(e);
  const dx = p.x - start.p.x;
  const dy = p.y - start.p.y;

  start.bases.forEach(([m,x,y]) => {{
    setTransform(m, x + dx, y + dy, getRotation(m));
  }});
}}

function endDrag() {{ dragging = false; start = null; }}

function wireEditable(el) {{
  el.addEventListener('pointerdown', e => {{
    e.stopPropagation();
    const sameGroup = selected && selected.dataset.group && selected.dataset.group === el.dataset.group && groupSelected;
    selectElement(el, sameGroup);
    startDrag(el, e);
  }});

  el.addEventListener('pointermove', e => dragElement(el,e));
  el.addEventListener('pointerup', endDrag);
  el.addEventListener('pointercancel', endDrag);

  el.addEventListener('dblclick', e => {{
    e.stopPropagation();
    openInlineEditor(el);
  }});
}}

allEditable().forEach(wireEditable);

function openInlineEditor(el) {{
  const text = el.querySelector('text');
  if (!text) return;

  const r = text.getBoundingClientRect();
  const cr = canvas.getBoundingClientRect();

  inlineEditor.style.display = 'block';
  inlineEditor.style.left = (r.left - cr.left - 4) + 'px';
  inlineEditor.style.top = (r.top - cr.top - 4) + 'px';
  inlineEditor.style.width = Math.max(100, r.width + 20) + 'px';
  inlineEditor.style.height = Math.max(28, r.height + 8) + 'px';
  inlineEditor.value = text.textContent;
  inlineEditor.style.fontFamily = text.getAttribute('font-family') || 'Arial';
  inlineEditor.style.fontSize = (text.getAttribute('font-size') || '14') + 'px';
  inlineEditor.style.fontWeight = text.getAttribute('font-weight') || 'normal';
  inlineEditor.focus();
  inlineEditor.select();
  inlineEditor._target = el;
}}

function commitInlineEditor() {{
  const el = inlineEditor._target;
  if (el) {{
    const t = el.querySelector('text');
    if (t) t.textContent = inlineEditor.value;
  }}
  inlineEditor.style.display = 'none';
  inlineEditor._target = null;
}}

inlineEditor.addEventListener('input', () => {{
  const el = inlineEditor._target;
  if (!el) return;
  const t = el.querySelector('text');
  if (t) t.textContent = inlineEditor.value;
}});
inlineEditor.addEventListener('keydown', e => {{
  if (e.key === 'Enter') commitInlineEditor();
  if (e.key === 'Escape') {{
    inlineEditor.style.display='none';
    inlineEditor._target=null;
  }}
}});
inlineEditor.addEventListener('blur', commitInlineEditor);

function formatTargets() {{
  if (!selected) return [];
  return groupSelected ? groupMembers(selected) : [selected];
}}

function updateText(fn) {{
  formatTargets().forEach(el => {{
    const t = el.querySelector('text');
    if (t) fn(t, el);
  }});
}}

document.getElementById('font').addEventListener('change', e =>
  updateText(t => {{ t.style.fontFamily = e.target.value; t.setAttribute('font-family', e.target.value); }})
);

document.getElementById('size').addEventListener('change', e =>
  updateText(t => {{ t.style.fontSize = e.target.value + 'px'; t.setAttribute('font-size', e.target.value); }})
);

document.getElementById('bold').addEventListener('click', () => {{
  const t = selectedText();
  if (!t) return;
  const makeBold = t.getAttribute('font-weight') !== 'bold';
  updateText(x => {{ x.style.fontWeight = makeBold ? 'bold' : 'normal'; x.setAttribute('font-weight', makeBold ? 'bold' : 'normal'); }});
  document.getElementById('bold').classList.toggle('active', makeBold);
}});

document.getElementById('italic').addEventListener('click', () => {{
  const t = selectedText();
  if (!t) return;
  const makeItalic = t.getAttribute('font-style') !== 'italic';
  updateText(x => {{ x.style.fontStyle = makeItalic ? 'italic' : 'normal'; x.setAttribute('font-style', makeItalic ? 'italic' : 'normal'); }});
  document.getElementById('italic').classList.toggle('active', makeItalic);
}});

document.getElementById('underline').addEventListener('click', () => {{
  const t = selectedText();
  if (!t) return;
  const makeUnderline = t.getAttribute('text-decoration') !== 'underline';
  updateText(x => {{ x.style.textDecoration = makeUnderline ? 'underline' : 'none'; x.setAttribute('text-decoration', makeUnderline ? 'underline' : 'none'); }});
  document.getElementById('underline').classList.toggle('active', makeUnderline);
}});

document.getElementById('rotation').addEventListener('input', e => {{
  if (!selected) return;
  const value = parseFloat(e.target.value) || 0;

  const targets = groupSelected ? groupMembers(selected) : [selected];
  targets.forEach(el => {{
    const [x,y] = getTranslate(el);
    setTransform(el, x, y, value);
  }});
}});

document.addEventListener('keydown', e => {{
  if (!selected || inlineEditor.style.display === 'block') return;
  if (!['ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].includes(e.key)) return;

  e.preventDefault();
  const step = e.shiftKey ? 10 : 2;
  const targets = groupSelected ? groupMembers(selected) : [selected];

  targets.forEach(el => {{
    const [x,y] = getTranslate(el);
    const nx = x + (e.key === 'ArrowLeft' ? -step : e.key === 'ArrowRight' ? step : 0);
    const ny = y + (e.key === 'ArrowUp' ? -step : e.key === 'ArrowDown' ? step : 0);
    setTransform(el, nx, ny, getRotation(el));
  }});
}});

document.getElementById('delete').addEventListener('click', () => {{
  if (!selected || selected.dataset.kind === 'column-label' || selected.dataset.kind === 'row-label' ||
      selected.dataset.kind === 'legend') return;
  selected.remove();
  selected = null;
  groupSelected = false;
}});

document.getElementById('addText').addEventListener('click', () => {{
  const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
  g.setAttribute('class', 'editable-item');
  g.dataset.kind = 'text-box';
  g.setAttribute('transform', 'translate(190,90)');

  const box = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
  box.setAttribute('class','selectionBox');
  box.setAttribute('x','-4'); box.setAttribute('y','-18');
  box.setAttribute('width','100'); box.setAttribute('height','28'); box.setAttribute('rx','3');
  box.setAttribute('fill','transparent');

  const t = document.createElementNS('http://www.w3.org/2000/svg', 'text');
  t.textContent = 'Text box';
  t.setAttribute('class', 'labelText');
  t.style.fontFamily = 'Arial';
  t.style.fontSize = '14px';
  t.setAttribute('font-family', 'Arial');
  t.setAttribute('font-size', '14');
  t.setAttribute('dominant-baseline','middle');

  g.appendChild(box);
  g.appendChild(t);
  svg.appendChild(g);
  wireEditable(g);
  selectElement(g, true);
  openInlineEditor(g);
}});

svg.addEventListener('pointerdown', e => {{
  if (e.target === svg || e.target.id === 'background') clearSelection();
}});

document.getElementById('exportSvg').addEventListener('click', () => {{
  const clone = svg.cloneNode(true);
  clone.querySelectorAll('.selected').forEach(x => x.classList.remove('selected'));
  clone.querySelectorAll('.selectionBox').forEach(x => {{
    x.setAttribute('fill','none');
    x.setAttribute('stroke','none');
  }});

  const source = '<?xml version="1.0" encoding="UTF-8"?>\\n' +
    new XMLSerializer().serializeToString(clone);
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([source],{{type:'image/svg+xml'}}));
  a.download='research_heatmap_edited.svg';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}});

document.getElementById('exportPng').addEventListener('click', () => {{
  const clone=svg.cloneNode(true);
  clone.querySelectorAll('.selected').forEach(x=>x.classList.remove('selected'));
  clone.querySelectorAll('.selectionBox').forEach(x=>{{x.setAttribute('fill','none');x.setAttribute('stroke','none');}});

  const source=new XMLSerializer().serializeToString(clone);
  const blob=new Blob([source],{{type:'image/svg+xml;charset=utf-8'}});
  const url=URL.createObjectURL(blob);
  const img=new Image();

  img.onload=()=>{{
    const w=parseFloat(svg.dataset.width), h=parseFloat(svg.dataset.height);
    const c=document.createElement('canvas');
    c.width=w*3; c.height=h*3;
    const ctx=c.getContext('2d');
    ctx.fillStyle='white';
    ctx.fillRect(0,0,c.width,c.height);
    ctx.drawImage(img,0,0,c.width,c.height);

    c.toBlob(b=>{{
      const a=document.createElement('a');
      a.href=URL.createObjectURL(b);
      a.download='research_heatmap_edited.png';
      a.click();
      setTimeout(()=>URL.revokeObjectURL(a.href),1000);
    }},'image/png');

    URL.revokeObjectURL(url);
  }};
  img.src=url;
}});
</script>
</body>
</html>
"""


# -----------------------------
# Data input
# -----------------------------
st.title("Research Heatmap Studio")
st.caption("Publication-ready correlation heatmaps · data → styling → interactive editing → export")
st.markdown('''<div style="height:1px;background:#eaecf0;margin:0.2rem 0 1rem 0;"></div>''', unsafe_allow_html=True)

st.sidebar.header("Data")

sample_choice = st.sidebar.selectbox(
    "Sample Data",
    ["None", "Pearson Correlation", "General Example Data"],
)

uploaded = st.sidebar.file_uploader("Upload CSV or TSV", type=["csv", "tsv", "txt"])
paste = st.sidebar.text_area("Or paste CSV / TSV data", height=140)

df = None
source_name = ""

if sample_choice == "Pearson Correlation":
    df = PEARSON_SAMPLE.copy()
    source_name = "Pearson Correlation sample"
elif sample_choice == "General Example Data":
    df = GENERAL_SAMPLE.copy()
    source_name = "General Example Data"
elif uploaded is not None:
    df = parse_text(uploaded.getvalue().decode("utf-8-sig"))
    source_name = uploaded.name
elif paste.strip():
    df = parse_text(paste)
    source_name = "Pasted data"

if df is None:
    st.info("Choose a sample dataset, upload a CSV/TSV file, or paste your data to begin.")
    st.stop()

# Editable source table. Changes persist through the current Streamlit session.
st.success(f"Loaded: {source_name}")

with st.expander("View / Edit Input Data", expanded=False):
    st.caption("Edit numeric/text values directly. Column headings can also be renamed below.")

    edited_df = st.data_editor(
        df,
        use_container_width=True,
        num_rows="dynamic",
        key="input_data_editor",
    )

    st.markdown("**Edit column headings**")
    heading_cols = st.columns(min(max(len(edited_df.columns), 1), 4))
    new_columns = []
    for idx, old_name in enumerate(edited_df.columns):
        with heading_cols[idx % len(heading_cols)]:
            new_name = st.text_input(
                f"Column {idx+1}",
                value=str(old_name),
                key=f"heading_{idx}_{source_name}",
            )
            new_columns.append(new_name if new_name.strip() else str(old_name))

    if new_columns != list(edited_df.columns):
        edited_df.columns = new_columns

    df = edited_df

auto_matrix = find_numeric_matrix(df)
auto_pearson = looks_like_pearson(auto_matrix)

st.sidebar.header("Heatmap")
pearson_mode = st.sidebar.checkbox("Pearson correlation mode", value=auto_pearson)

p_matrix = None

if pearson_mode:
    # Raw-data Pearson: calculate r and p directly from the supplied observations.
    numeric = df.select_dtypes(include="number")

    if numeric.shape[1] >= 2 and not auto_pearson:
        matrix = numeric.corr(method="pearson")

        p_matrix = pd.DataFrame(
            np.nan,
            index=matrix.index,
            columns=matrix.columns,
        )

        for i, a in enumerate(numeric.columns):
            for j, b in enumerate(numeric.columns):
                pair = pd.concat([numeric[a], numeric[b]], axis=1).dropna()
                if len(pair) >= 3:
                    p_matrix.iloc[i, j] = stats.pearsonr(pair.iloc[:, 0], pair.iloc[:, 1]).pvalue

        n = int(len(numeric))
        st.sidebar.caption(f"Pearson r and p are calculated directly from the supplied data (n={n}).")

    elif auto_matrix is not None:
        # If the user supplied a correlation matrix rather than observations,
        # p-values require the underlying sample size.
        matrix = auto_matrix
        n = st.sidebar.number_input("Sample size (n)", min_value=3, value=20, step=1)
        st.sidebar.caption("Correlation-matrix input: p-values use the supplied n because raw observations are not present.")
    else:
        st.warning("Pearson mode requires at least two numeric columns or a square correlation matrix.")
        st.stop()

    shape = st.sidebar.selectbox("Shape", ["square", "upper", "lower"])
    diagonal = st.sidebar.checkbox("Show diagonal", value=True)
    annotation = st.sidebar.selectbox(
        "Cell annotation",
        ["r-value only", "p-value only", "r-value with stars", "p-value with stars"],
    )
    alpha = st.sidebar.selectbox("Significance threshold (α)", [0.05, 0.01, 0.001])

    if annotation in ("p-value only", "p-value with stars"):
        st.sidebar.info("* p < 0.05   ** p < 0.01   *** p < 0.001")

else:
    numeric = df.select_dtypes(include="number")
    if numeric.shape[1] < 2:
        st.warning("At least two numeric columns are required to generate a correlation heatmap.")
        st.stop()

    matrix = numeric.corr(method="pearson")
    shape, diagonal, annotation, alpha = "square", True, "none", 0.05
    n = len(numeric)

palette_name = st.sidebar.selectbox("Colour palette", list(PALETTES.keys()))
show_values = st.sidebar.checkbox("Show cell values", value=True)
decimals = st.sidebar.number_input("Decimals", min_value=0, max_value=5, value=2)

arr = matrix.to_numpy(dtype=float)
if pearson_mode:
    vmin, vmax = -1.0, 1.0
else:
    vmin, vmax = float(np.nanmin(arr)), float(np.nanmax(arr))
    if vmin == vmax:
        vmax = vmin + 1

cell_width = st.sidebar.number_input(
    "Cell width (px)", min_value=15.0, max_value=180.0, value=62.0, step=1.0
)

cell_height = st.sidebar.number_input(
    "Cell height (px)", min_value=15.0, max_value=180.0, value=62.0, step=1.0
)

cell_gap = st.sidebar.number_input(
    "Cell gap (px)",
    min_value=0.0,
    max_value=30.0,
    value=0.0,
    step=1.0,
    help="Separates adjacent heatmap cells. 0 = touching cells."
)

corner_radius = st.sidebar.number_input(
    "Corner radius (px)",
    min_value=0.0,
    max_value=30.0,
    value=0.0,
    step=1.0,
    help="Rounds the corners of each heatmap cell. 0 = square corners."
)

legend_gap = st.sidebar.number_input(
    "Legend marking gap",
    min_value=0.000001,
    value=0.5 if (vmax - vmin) > 1 else 0.1,
    step=0.1,
    format="%.6g",
    help="Example: 0.1 gives -1, -0.9, -0.8 ... +1 for a -1 to +1 scale.",
)

svg = build_svg(
    matrix,
    PALETTES[palette_name],
    vmin,
    vmax,
    show_values,
    decimals,
    shape,
    annotation,
    n,
    alpha,
    diagonal,
    legend_gap=legend_gap,
    p_matrix=p_matrix,
    cell_width=cell_width,
    cell_height=cell_height,
    cell_gap=cell_gap,
    corner_radius=corner_radius,
)

st.subheader("Interactive Preview")
st.markdown(
    '<span class="preview-note">Click a parameter to move its group · click again to edit individually · Arrow keys nudge 2 px · Shift + Arrow nudge 10 px · Double-click text to edit</span>',
    unsafe_allow_html=True,
)

components.html(editor_html(svg), height=780, scrolling=False)

