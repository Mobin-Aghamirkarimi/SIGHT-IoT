# -*- coding: utf-8 -*-
"""Shared visual style for the figures of the paper.

Design rules
  * Categorical colours from the Okabe-Ito set (safe for colour-vision deficiency); sequential maps with
    monotone lightness, so that the order survives greyscale print.
  * Every colour is paired with a marker or hatch so that no information is carried by colour alone.
  * No frames around axes, no heavy grids, no titles inside the plot area other than the panel name.
  * Type at journal sizes, sans-serif or serif (as the body text);
    vector output with embedded TrueType fonts (fonttype 42).
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

# ----------------------------------------------------------------------------- palette
INK = "#16212E"        # text and axes
INK_SOFT = "#55637A"   # secondary text, ticks
RULE = "#D3DAE3"       # grid lines
CANVAS = "#FFFFFF"

# Categorical colours: the Okabe-Ito set, distinguishable under the common forms of colour-vision deficiency.
BLUE = "#0072B2"
VERMILLION = "#D55E00"
AMBER = "#E69F00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
GREY = "#6F7782"

# Aliases of the palette (same roles).
TEAL, ORANGE, INDIGO, GOLD, EMERALD, ROSE, SLATE = BLUE, VERMILLION, PURPLE, AMBER, GREEN, SKY, GREY

# One colour per model family, fixed across all figures of the paper.
MODEL_COLOUR = {
    "llama3.2": BLUE,
    "gemma2:2b": VERMILLION,
    "granite3.1-dense:2b": PURPLE,
    "qwen2.5:3b": AMBER,
    "llama3.1:8b": GREEN,
}
# One colour per staleness detector.
DETECTOR_COLOUR = {
    "belief": BLUE,
    "age gate": VERMILLION,
    "E7": PURPLE,
    "E2": AMBER,
    "margin only": GREY,
    "markov": GREEN,
    "hazard": SKY,
}
# Conventions shared by every figure: open marker = without the guard or gate, filled marker = behind it;
# dashed line = guard bound; dotted line = gated 5-NN vote; diamond = evaluated loss sequence of a regime;
# star = the recorded Trace link.
# Model names as in the tables of the paper: family and release, size in parentheses.
MODEL_LABEL = {
    "llama3.2": "Llama 3.2 (3B)",
    "gemma2:2b": "Gemma 2 (2B)",
    "granite3.1-dense:2b": "Granite 3.1 (2B)",
    "qwen2.5:3b": "Qwen 2.5 (3B)",
    "llama3.1:8b": "Llama 3.1 (8B)",
}
# Short names as in the running text (used where space is narrow).
MODEL_SHORT = {
    "llama3.2": "Llama 3.2",
    "gemma2:2b": "Gemma 2",
    "granite3.1-dense:2b": "Granite 3.1",
    "qwen2.5:3b": "Qwen 2.5",
    "llama3.1:8b": "Llama 3.1 8B",
}
SMALL_MODELS = ["llama3.2", "gemma2:2b", "granite3.1-dense:2b", "qwen2.5:3b"]
LARGE_MODEL = "llama3.1:8b"

REGIME_LABEL = {"burst": "Burst regime", "chronic": "Chronic regime"}

# Sequential colour map for rates (cream = low, deep teal = high).  Lightness falls monotonically, so the order
# survives greyscale print.
CMAP_SEQ = LinearSegmentedColormap.from_list(
    "seq", ["#FDF4E7", "#F7D9A8", "#EDB06A", "#8FB9B0", "#2E8494", "#0A4E5C"])

COL_W = 3.5     # IEEE single-column width (inches)
DBL_W = 7.16    # IEEE double-column width (inches)
MIN_PT = 7.0    # smallest type size on the printed page (points)


def pt(size, print_scale=1.0):
    """Type size to set in the drawing so that it prints at least at MIN_PT after the figure is scaled by
    print_scale (printed width / drawn width) in the paper."""
    return max(size, MIN_PT / print_scale)


FONTS = {
    # Sans: Liberation Sans (metric twin of Arial).
    "sans": dict(family="sans-serif", key="font.sans-serif",
                 names=["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"], math="Liberation Sans"),
    # Serif: Liberation Serif (metric twin of Times New Roman), the face of the IEEE body text.
    "serif": dict(family="serif", key="font.serif",
                  names=["Liberation Serif", "Times New Roman", "Times", "DejaVu Serif"], math="Liberation Serif"),
}


def _pick_font(names):
    """Return the first available font family name from `names`."""
    import matplotlib.font_manager as fm
    avail = {f.name for f in fm.fontManager.ttflist}
    for n in names:
        if n in avail:
            return n
    return names[0]


def setup(scale=1.0, font="sans"):
    """Apply the global style. Call once before the first figure is created.  font: "sans" or "serif"."""
    f = FONTS[font]
    m = _pick_font(f["names"])
    plt.rcParams.update({
        "font.family": f["family"],
        f["key"]: f["names"],
        "mathtext.fontset": "custom",
        "mathtext.rm": m,
        "mathtext.it": f"{m}:italic",
        "mathtext.bf": f"{m}:bold",
        "mathtext.cal": m,
        "mathtext.sf": m,

        "font.size": 8 * scale,
        "axes.labelsize": 8.5 * scale,
        "axes.titlesize": 9 * scale,
        "xtick.labelsize": 7.5 * scale,
        "ytick.labelsize": 7.5 * scale,
        "legend.fontsize": 7.5 * scale,

        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK_SOFT,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,

        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": CANVAS,
        "figure.facecolor": CANVAS,
        "savefig.facecolor": CANVAS,

        "axes.grid": False,
        "grid.color": RULE,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.55,

        "lines.linewidth": 1.5,
        "lines.markersize": 4.6,
        "lines.markeredgewidth": 1.1,
        "patch.linewidth": 0.5,

        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,

        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#444444",
        "legend.framealpha": 1.0,
        "legend.fancybox": False,
        "legend.borderpad": 0.4,
        "legend.handlelength": 1.5,
        "legend.columnspacing": 1.4,
        "legend.handletextpad": 0.5,

        "figure.dpi": 160,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


# ----------------------------------------------------------------------------- recurring elements
def grid(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=RULE, linewidth=0.45, alpha=0.55)


def despine(ax, keep=("left", "bottom")):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)


def shared_legend(fig, handles, labels, ncol=None, y=1.10, **kw):
    fig.legend(handles=handles, labels=labels, loc="upper center", bbox_to_anchor=(0.5, y),
               ncol=ncol or len(labels), frameon=True, facecolor="white", edgecolor="#444444",
               framealpha=1.0, fancybox=False, **kw)
    fig.legends[-1].get_frame().set_linewidth(0.6)


def panel_tag(ax, letter, dx=-0.14, dy=1.08, size=9):
    """Panel label (a), (b), ... at the upper left of an axes."""
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes, fontsize=size, fontweight="bold",
            va="top", ha="left", color=INK)


def lighten(colour, amount=0.5):
    r, g, b = to_rgb(colour)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def watermark(fig, text):
    """Large diagonal stamp; used for figures drawn from synthetic test input."""
    fig.text(0.5, 0.5, text, ha="center", va="center", rotation=20, fontsize=28, color=ROSE,
             alpha=0.35, fontweight="bold", zorder=100)


def fit_size(make, width, height=None, steps=5, tol=0.004):
    """Draw at a given printed size.  make(w, h) builds and returns the figure for a canvas of w x h inches; the
    canvas is adjusted until the saved figure (tight bounding box plus padding) measures width x height inches,
    so that type sizes set in points print at exactly that size when the figure is included at `width`.
    height=None keeps the canvas height.  Returns the figure of the last step."""
    pad = 2 * plt.rcParams["savefig.pad_inches"]
    w, h = width, height or 2.0
    fig = None
    for _ in range(steps):
        if fig is not None:
            plt.close(fig)
        fig = make(w, h)
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        dw = width - (bb.width + pad)
        dh = 0.0 if height is None else height - (bb.height + pad)
        if abs(dw) < tol and abs(dh) < tol:
            break
        w, h = w + dw, h + dh
    return fig


def save(fig, path_without_ext, formats=("pdf", "png"), dpi=400, close=True):
    d = os.path.dirname(path_without_ext)
    if d:
        os.makedirs(d, exist_ok=True)
    for ext in formats:
        fig.savefig(f"{path_without_ext}.{ext}", dpi=dpi)
    if close:
        plt.close(fig)


# ----------------------------------------------------------------------------- semantic colours
# One meaning per colour in every main-text figure: grey = without the guard or gate (context), blue = behind the
# guard or gate and the belief that drives it (the message), vermillion = the age gate (the comparator), green = a
# measure that corrects the plant state (fresh reading on an alarm, transmitter-side remedy).  Open marker = without
# the guard or gate, filled marker = behind it.
UNGUARDED = "#8E98A5"
GUARDED = BLUE
COMPARATOR = VERMILLION
STATE_FIX = GREEN
CONTEXT = "#B9C0C9"    # further reference detectors


# ----------------------------------------------------------------------------- shared look of the printed figures
# The same roles as the architecture figure: orange = risk / no protection, deep teal = protection (the guard, the
# staleness belief, the gate), light teal + hatch = evidence check, greys = references, sand = physical plant.
MAIN_INK = "#1F2A33"
MAIN_RULE = "#E3E0D8"
MAIN_GRID = "#EEEAE2"
RISK = "#D55E00"
RISK_FILL = "#FBE3C8"
PROTECT = "#0F6E7A"
PROTECT_FILL = "#CDE5E3"
CHECK = "#78A8A0"
REF1, REF2, REF3 = "#555555", "#8A8A8A", "#B5B5B5"
SAND = "#F3E6CC"
SAND_EDGE = "#B8955A"
NA_FILL = "#F2F2F2"

# Sequential map for magnitudes: cream -> orange -> teal, lightness strictly falling (L* 97, 88, 76, 65, 51, 30).
SEQ_STOPS = ["#FDF4E7", "#F7D9A8", "#EDB06A", "#78A8A0", "#2E8494", "#0A4E5C"]
CMAP_CELLS = LinearSegmentedColormap.from_list("cells", SEQ_STOPS)
# Diverging map for differences: teal (negative) - cream - orange (positive).
DIV_STOPS = ["#0A4E5C", "#2E8494", "#9CC9C2", "#FAF5EC", "#EDB06A", "#C9772F", "#8C4A1F"]
CMAP_DIV = LinearSegmentedColormap.from_list("div", DIV_STOPS)


def lightness(colour):
    """CIE L* of an sRGB colour (0-100)."""
    def lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(c) for c in to_rgb(colour))
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return 116 * (y ** (1 / 3) if y > 0.008856 else 7.787 * y + 16 / 116) - 16


def text_on(colour, threshold=55):
    """Ink on light cells, white on dark cells."""
    return MAIN_INK if lightness(colour) > threshold else "white"


def setup_print(scale=1.0):
    """Serif style of the printed figures: thin axes, ink text, no frames."""
    setup(scale, font="serif")
    plt.rcParams.update({
        "text.color": MAIN_INK, "axes.labelcolor": MAIN_INK, "axes.edgecolor": MAIN_INK,
        "xtick.color": MAIN_INK, "ytick.color": MAIN_INK, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0,
        "hatch.linewidth": 0.6, "hatch.color": MAIN_INK,
    })
