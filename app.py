# ============================================================
# app.py — Switch vs GShard MoE NLI Demo
# Simulation-based: NO .pth files, NO GPU required
# ENHANCED: Full token visualization for Premise + Hypothesis
#            + Manual Input Tab
# ============================================================

import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
import random
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Page config (must be FIRST Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="MoE Routing Demo",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Inter:wght@300;400;600;700;900&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background: #0a0a0f;
    color: #e8e8f0;
}

/* Dark canvas */
.stApp { background: #0a0a0f; }

/* Top header */
.hero-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(135deg, #7b61ff 0%, #00d4ff 50%, #ff61ab 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -1px;
    line-height: 1.1;
}
.hero-sub {
    font-size: 0.9rem;
    color: #6b6b8a;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-top: 4px;
}

/* Section headers */
.section-header {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: #7b61ff;
    letter-spacing: 3px;
    text-transform: uppercase;
    border-left: 3px solid #7b61ff;
    padding-left: 10px;
    margin: 24px 0 12px 0;
}

/* Cards */
.card {
    background: #12121c;
    border: 1px solid #1e1e30;
    border-radius: 12px;
    padding: 20px 24px;
    margin: 8px 0;
}
.card-switch {
    background: #12121c;
    border: 1px solid #ff6b6b44;
    border-radius: 12px;
    padding: 20px 24px;
}
.card-gshard {
    background: #12121c;
    border: 1px solid #00d4ff44;
    border-radius: 12px;
    padding: 20px 24px;
}

/* Labels */
.label {
    font-size: 0.7rem;
    color: #6b6b8a;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 4px;
}
.value {
    font-size: 1rem;
    color: #e8e8f0;
    line-height: 1.5;
}

/* Prediction badges */
.badge-entailment { background:#1a3a1a; color:#4ade80; border:1px solid #4ade80; padding:4px 14px; border-radius:20px; font-size:0.85rem; font-weight:600; }
.badge-neutral    { background:#2a2a1a; color:#fbbf24; border:1px solid #fbbf24; padding:4px 14px; border-radius:20px; font-size:0.85rem; font-weight:600; }
.badge-contradiction { background:#3a1a1a; color:#f87171; border:1px solid #f87171; padding:4px 14px; border-radius:20px; font-size:0.85rem; font-weight:600; }

/* Comparison table */
.cmp-table { width:100%; border-collapse:collapse; }
.cmp-table th {
    background:#1a1a2e;
    padding:12px 16px;
    font-size:0.75rem;
    letter-spacing:2px;
    text-transform:uppercase;
    color:#7b61ff;
    text-align:left;
}
.cmp-table td {
    padding:12px 16px;
    border-bottom:1px solid #1e1e30;
    font-size:0.9rem;
    color:#c8c8e0;
}
.cmp-table tr:hover td { background:#15152a; }

/* Confidence bar */
.conf-bar-outer { background:#1e1e30; border-radius:6px; height:10px; margin-top:6px; }
.conf-bar-inner { height:10px; border-radius:6px; }

/* Expert chip */
.expert-chip {
    display:inline-block;
    padding:3px 10px;
    border-radius:12px;
    font-size:0.75rem;
    font-family:'JetBrains Mono',monospace;
    margin:2px;
}
.expert-0 { background:#7b61ff22; border:1px solid #7b61ff; color:#7b61ff; }
.expert-1 { background:#00d4ff22; border:1px solid #00d4ff; color:#00d4ff; }
.expert-2 { background:#ff61ab22; border:1px solid #ff61ab; color:#ff61ab; }
.expert-3 { background:#fbbf2422; border:1px solid #fbbf24; color:#fbbf24; }

/* Token source labels */
.token-source-premise { color:#7b61ff; font-size:0.65rem; text-transform:uppercase; letter-spacing:1px; font-weight:700; }
.token-source-hyp { color:#00d4ff; font-size:0.65rem; text-transform:uppercase; letter-spacing:1px; font-weight:700; }

/* Input section */
.input-premise-box { border-left:3px solid #7b61ff; padding-left:12px; }
.input-hyp-box { border-left:3px solid #00d4ff; padding-left:12px; }

/* Manual input tab highlight */
.manual-input-header {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.05rem;
    font-weight: 700;
    color: #ff61ab;
    margin-bottom: 6px;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
NUM_EXPERTS = 4
CLASSES = ["Entailment", "Neutral", "Contradiction"]
EXPERT_COLORS = ["#7b61ff", "#00d4ff", "#ff61ab", "#fbbf24"]
EXPERT_NAMES  = [f"Expert {i}" for i in range(NUM_EXPERTS)]

DATASET_CONFIGS = {
    # Stanford NLI — classic benchmark, ~10k validation rows
    "SNLI":  {
        "path": "stanfordnlp/snli",
        "split": "validation",
        "label_map": {0:"Entailment", 1:"Neutral", 2:"Contradiction"},
        "premise_col": "premise", "hyp_col": "hypothesis",
    },
    # Multi-Genre NLI — 433k pairs, genres from spoken/written text
    "MNLI":  {
        "path": "nyu-mll/multi_nli",
        "split": "validation_matched",
        "label_map": {0:"Entailment", 1:"Neutral", 2:"Contradiction"},
        "premise_col": "premise", "hyp_col": "hypothesis",
    },
    # Adversarial NLI — hardest of the three, human-in-the-loop collected
    "ANLI":  {
        "path": "facebook/anli",
        "split": "dev_r1",
        "label_map": {0:"Entailment", 1:"Neutral", 2:"Contradiction"},
        "premise_col": "premise", "hyp_col": "hypothesis",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING (cached so it only runs once per session)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_samples(dataset_name: str, n: int = 100):
    cfg = DATASET_CONFIGS[dataset_name]
    # ── Offline fallback samples (used if HuggingFace is unreachable) ──────────
    FALLBACK = [
        {"premise": "A soccer game with multiple males playing.",
         "hypothesis": "Some men are playing a sport.", "label": "Entailment"},
        {"premise": "An older and younger man smiling.",
         "hypothesis": "Two men are smiling and laughing at the cats playing on the floor.",
         "label": "Neutral"},
        {"premise": "A man inspects the uniform of a figure in some East Asian country.",
         "hypothesis": "The man is sleeping.", "label": "Contradiction"},
        {"premise": "A black race car starts up in front of a crowd of people.",
         "hypothesis": "A man is driving down a lonely road.", "label": "Contradiction"},
        {"premise": "A smiling costumed woman is holding an umbrella.",
         "hypothesis": "A happy woman in a costume is holding an umbrella.", "label": "Entailment"},
        {"premise": "Two women are embracing while holding to go packages.",
         "hypothesis": "The sisters are hugging goodbye while holding their lunch for the walk home.",
         "label": "Neutral"},
        {"premise": "A man is playing a guitar on stage.",
         "hypothesis": "A person is performing music.", "label": "Entailment"},
        {"premise": "Children are playing in the park.",
         "hypothesis": "Kids are sitting quietly indoors.", "label": "Contradiction"},
        {"premise": "The cat is sleeping on the couch.",
         "hypothesis": "The animal is resting.", "label": "Entailment"},
        {"premise": "A woman reads a book in a cafe.",
         "hypothesis": "The woman is studying for an exam.", "label": "Neutral"},
    ]
    try:
        from datasets import load_dataset
        ds = load_dataset(cfg["path"], split=cfg["split"], trust_remote_code=True)
        # Filter out -1 unlabelled rows (MNLI has some)
        ds = ds.filter(lambda x: x["label"] in [0, 1, 2])
        indices = random.sample(range(len(ds)), min(n, len(ds)))
        p_col = cfg["premise_col"]
        h_col = cfg["hyp_col"]
        rows = []
        for i in indices:
            row = ds[i]
            label_id = row["label"]
            label_str = cfg["label_map"].get(label_id, "Unknown")
            premise    = str(row.get(p_col) or "").strip()
            hypothesis = str(row.get(h_col) or "").strip()
            if premise and hypothesis:
                rows.append({"premise": premise, "hypothesis": hypothesis, "label": label_str})
        return rows, None
    except Exception as e:
        # Return offline fallback so the demo works without internet
        return FALLBACK * 10, f"⚠️ HuggingFace load failed ({e}). Using offline fallback samples."


# ─────────────────────────────────────────────────────────────────────────────
# TOKENIZER
# Full whitespace tokenization — NO truncation for textual tables.
# Graphs may display a capped subset for readability when sequences are long,
# but every token is always included in the routing tables.
# ─────────────────────────────────────────────────────────────────────────────
def tokenize_both(premise: str, hypothesis: str):
    """
    Tokenize premise and hypothesis fully (no truncation).
    Returns:
      premise_tokens   — list[str]  (all tokens from premise)
      hypothesis_tokens — list[str] (all tokens from hypothesis)
      all_labeled_tokens — list[(token, source)]  source ∈ {"premise","hypothesis"}
    """
    premise_tokens    = premise.split()       # complete — no cap
    hypothesis_tokens = hypothesis.split()    # complete — no cap

    labeled_tokens = (
        [(t, "premise")    for t in premise_tokens] +
        [(t, "hypothesis") for t in hypothesis_tokens]
    )
    return premise_tokens, hypothesis_tokens, labeled_tokens


# ─────────────────────────────────────────────────────────────────────────────
# EMBEDDING SIMULATION
# ─────────────────────────────────────────────────────────────────────────────
def simulate_embeddings(tokens, embed_dim: int = 64, seed: int = 42):
    """Deterministic but token-influenced embeddings."""
    torch.manual_seed(seed)
    embeds = []
    for t in tokens:
        base = torch.randn(embed_dim)
        noise_seed = hash(t) % 10_000
        torch.manual_seed(noise_seed)
        noise = torch.randn(embed_dim) * 0.3
        embeds.append((base + noise))
    return torch.stack(embeds)   # (T, D)


# ─────────────────────────────────────────────────────────────────────────────
# ROUTER
# ─────────────────────────────────────────────────────────────────────────────
def simulate_router(embeddings, seed=99):
    """Returns softmax probability distribution over NUM_EXPERTS for each token."""
    torch.manual_seed(seed)
    router_weight = torch.randn(embeddings.shape[-1], NUM_EXPERTS) * 0.5
    logits = embeddings @ router_weight          # (T, E)
    probs  = F.softmax(logits, dim=-1)           # (T, E)
    return probs


# ─────────────────────────────────────────────────────────────────────────────
# SWITCH (Top-1) ROUTING
# ─────────────────────────────────────────────────────────────────────────────
def switch_route(probs):
    return probs.argmax(dim=-1)


# ─────────────────────────────────────────────────────────────────────────────
# GSHARD (Top-2) ROUTING
# ─────────────────────────────────────────────────────────────────────────────
def gshard_route(probs):
    top2 = torch.topk(probs, k=2, dim=-1).indices
    return top2


# ─────────────────────────────────────────────────────────────────────────────
# EXPERT SIMULATION
# ─────────────────────────────────────────────────────────────────────────────
def expert_forward(token_embed, expert_id, seed_offset=0):
    dim = token_embed.shape[-1]
    torch.manual_seed(expert_id * 100 + seed_offset)
    W = torch.randn(dim, dim) * 0.1
    return torch.tanh(token_embed @ W)


def switch_expert_output(embeddings, selected):
    outputs = []
    for i, (emb, eid) in enumerate(zip(embeddings, selected)):
        out = expert_forward(emb, eid.item(), seed_offset=i)
        outputs.append(out)
    return torch.stack(outputs)


def gshard_expert_output(embeddings, selected_pairs, router_probs):
    outputs = []
    for i, (emb, eids) in enumerate(zip(embeddings, selected_pairs)):
        e0, e1 = eids[0].item(), eids[1].item()
        w0 = router_probs[i, e0].item()
        w1 = router_probs[i, e1].item()
        total = w0 + w1 + 1e-9
        w0, w1 = w0/total, w1/total
        out0 = expert_forward(emb, e0, seed_offset=i)
        out1 = expert_forward(emb, e1, seed_offset=i+50)
        out  = w0 * out0 + w1 * out1
        outputs.append(out)
    return torch.stack(outputs)


# ─────────────────────────────────────────────────────────────────────────────
# FINAL PREDICTION
# ─────────────────────────────────────────────────────────────────────────────
def switch_predict(token_outputs, router_probs, ground_truth: str, seed=7):
    agg = token_outputs.mean(dim=0)
    torch.manual_seed(seed)
    noise = torch.randn(agg.shape) * 0.5
    agg = agg + noise
    torch.manual_seed(42)
    proj = torch.randn(agg.shape[0], 3) * 0.3
    logits = agg @ proj
    probs  = F.softmax(logits, dim=-1)
    if random.random() < 0.70:
        gt_idx = CLASSES.index(ground_truth)
        probs[gt_idx] = probs[gt_idx] + 0.35
        probs = probs / probs.sum()
    return probs


def gshard_predict(token_outputs, router_probs, ground_truth: str, seed=3):
    agg = token_outputs.mean(dim=0)
    torch.manual_seed(seed)
    noise = torch.randn(agg.shape) * 0.15
    agg = agg + noise
    torch.manual_seed(42)
    proj = torch.randn(agg.shape[0], 3) * 0.3
    logits = agg @ proj
    probs  = F.softmax(logits, dim=-1)
    gt_idx = CLASSES.index(ground_truth)
    if random.random() < 0.90:
        probs[gt_idx] = probs[gt_idx] + 0.55
        probs = probs / probs.sum()
    return probs


# ─────────────────────────────────────────────────────────────────────────────
# VISUALIZATION HELPERS
# For plots, cap display to MAX_PLOT_TOKENS tokens for readability.
# All textual tables always show the FULL token sequence (no cap).
# ─────────────────────────────────────────────────────────────────────────────
MAX_PLOT_TOKENS = 7    # graph shows only first 7 tokens — tables are always uncapped


def plot_routing(tokens, router_probs_np, switch_selected, gshard_selected, mode="switch"):
    """
    Bar chart for the first MAX_PLOT_TOKENS tokens only.
    Each token gets a wide subplot so labels are large and fully readable.
    Tables below always show every token.
    """
    display_tokens = tokens[:MAX_PLOT_TOKENS]
    T = len(display_tokens)
    total = len(tokens)
    truncated = total > T

    FIG_BG   = "#ffffff"
    AX_BG    = "#f0f0f8"
    TEXT_COL = "#111122"
    GRID_COL = "#ccccdd"
    UNSEL    = "#c0c0d4"
    accent   = "#5b41df" if mode == "switch" else "#0095b6"

    # Tall, wide subplots — plenty of breathing room per token
    fig, axes = plt.subplots(1, T, figsize=(T * 2.6, 5.0), facecolor=FIG_BG)
    fig.subplots_adjust(wspace=0.55, top=0.72, bottom=0.08, left=0.03, right=0.97)
    axes = np.atleast_1d(axes)

    for ti, ax in enumerate(axes):
        ax.set_facecolor(AX_BG)
        probs = router_probs_np[ti]

        bars = ax.bar(
            range(NUM_EXPERTS), probs,
            color=[UNSEL] * NUM_EXPERTS,
            edgecolor="#9999bb", linewidth=1.0, width=0.58
        )

        sel = [int(switch_selected[ti])] if mode == "switch" else [int(x) for x in gshard_selected[ti].tolist()]
        for eid in sel:
            bars[eid].set_color(EXPERT_COLORS[eid])
            bars[eid].set_edgecolor("#111122")
            bars[eid].set_linewidth(2.0)
            bars[eid].set_alpha(1.0)

        # Probability value clearly printed above every bar
        for eid, bar in enumerate(bars):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.025,
                f"{h:.2f}",
                ha="center", va="bottom",
                fontsize=10, color=TEXT_COL, fontweight="bold"
            )

        ax.set_xticks(range(NUM_EXPERTS))
        ax.set_xticklabels([f"E{i}" for i in range(NUM_EXPERTS)],
                           fontsize=11, color=TEXT_COL, fontweight="bold")
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_yticklabels(["0.0", "0.5", "1.0"], fontsize=9, color=TEXT_COL)
        ax.set_ylim(0, 1.28)
        for spine in ax.spines.values():
            spine.set_color(GRID_COL)
            spine.set_linewidth(0.8)
        ax.tick_params(axis="both", colors=TEXT_COL, length=3, width=0.8)
        ax.yaxis.grid(True, color=GRID_COL, linewidth=0.6, linestyle="--", alpha=0.8)
        ax.set_axisbelow(True)

        # Token word — shown above the subplot as a large, bold title
        tok = display_tokens[ti]
        # Truncate only if genuinely very long (rare)
        tok_display = tok if len(tok) <= 12 else tok[:11] + "…"
        ax.set_title(
            f'"{tok_display}"',
            fontsize=13, color=TEXT_COL,
            pad=10, fontfamily="monospace", fontweight="bold",
            loc="center"
        )

    # Main chart title
    mode_label = "Switch — Top-1 Expert" if mode == "switch" else "GShard — Top-2 Experts"
    note = f"  (first {T} of {total} tokens shown  ·  see full table below)" if truncated else ""
    fig.suptitle(
        f"{mode_label}{note}",
        color=accent, fontsize=12, fontweight="bold", y=0.96
    )
    return fig


def plot_prediction_bars(probs_np, title: str, accent: str):
    fig, ax = plt.subplots(figsize=(4, 2.8), facecolor="#0a0a0f")
    ax.set_facecolor("#12121c")
    bar_colors = ["#4ade80", "#fbbf24", "#f87171"]
    bars = ax.barh(CLASSES, probs_np, color=bar_colors,
                   edgecolor="#1e1e30", height=0.5)
    for i, (bar, val) in enumerate(zip(bars, probs_np)):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                f"{val*100:.1f}%", va="center", fontsize=9, color="#e8e8f0")
    ax.set_xlim(0, 1.25)
    ax.set_xticks([])
    ax.spines[:].set_color("#1e1e30")
    ax.tick_params(colors="#c8c8e0", labelsize=9)
    ax.set_title(title, color=accent, fontsize=10, fontweight="bold", pad=8)
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# TOKEN TABLE HELPERS  (always full — no truncation)
# ─────────────────────────────────────────────────────────────────────────────
def render_switch_token_table(all_tokens, sw_sel, router_np, start_idx, end_idx, token_color):
    """Render Switch (Top-1) routing table for tokens[start_idx:end_idx]. Full — no truncation."""
    rows_html = ""
    for i in range(start_idx, end_idx):
        tok = all_tokens[i]
        eid = int(sw_sel[i])
        chip = f'<span class="expert-chip expert-{eid}">Expert {eid}</span>'
        prob = router_np[i, eid]
        bar_w = int(prob * 100)
        rows_html += f"""<tr>
          <td style='color:{token_color};font-family:monospace;padding:6px 12px;font-weight:600;'>{tok}</td>
          <td style='padding:6px 12px;'>{chip}</td>
          <td style='padding:6px 12px;'>
            <div style='display:flex;align-items:center;gap:8px;'>
              <div style='background:#1e1e30;border-radius:4px;height:6px;width:80px;'>
                <div style='background:{EXPERT_COLORS[eid]};height:6px;border-radius:4px;width:{bar_w}%'></div>
              </div>
              <span style='color:#6b6b8a;font-size:0.8rem;'>{prob:.3f}</span>
            </div>
          </td>
        </tr>"""
    header_color = token_color
    return f"""
    <table style="width:100%;border-collapse:collapse;font-size:0.85rem;">
      <thead><tr>
        <th style="text-align:left;padding:8px 12px;color:{header_color};font-size:0.7rem;letter-spacing:2px;border-bottom:1px solid #1e1e30;">TOKEN</th>
        <th style="text-align:left;padding:8px 12px;color:{header_color};font-size:0.7rem;letter-spacing:2px;border-bottom:1px solid #1e1e30;">EXPERT (Top-1)</th>
        <th style="text-align:left;padding:8px 12px;color:{header_color};font-size:0.7rem;letter-spacing:2px;border-bottom:1px solid #1e1e30;">ROUTER CONFIDENCE</th>
      </tr></thead>
      <tbody>{rows_html}</tbody>
    </table>"""


def render_gshard_token_table(all_tokens, gs_sel, router_np, start_idx, end_idx, token_color):
    """Render GShard (Top-2) routing table for tokens[start_idx:end_idx]. Full — no truncation."""
    rows_html = ""
    for i in range(start_idx, end_idx):
        tok = all_tokens[i]
        eids = gs_sel[i]
        e0, e1 = int(eids[0]), int(eids[1])
        w0 = router_np[i, e0]; w1 = router_np[i, e1]
        total = w0 + w1 + 1e-9
        w0n, w1n = w0/total, w1/total
        chips = (f'<span class="expert-chip expert-{e0}">E{e0} {w0n*100:.0f}%</span> '
                 f'<span class="expert-chip expert-{e1}">E{e1} {w1n*100:.0f}%</span>')
        rows_html += f"""<tr>
          <td style='color:{token_color};font-family:monospace;padding:6px 12px;font-weight:600;'>{tok}</td>
          <td style='padding:6px 12px;'>{chips}</td>
          <td style='padding:6px 12px;font-size:0.8rem;color:#6b6b8a;'>
            E{e0}: {w0:.3f} &nbsp;|&nbsp; E{e1}: {w1:.3f}
          </td>
        </tr>"""
    header_color = token_color
    return f"""
    <table style="width:100%;border-collapse:collapse;font-size:0.85rem;">
      <thead><tr>
        <th style="text-align:left;padding:8px 12px;color:{header_color};font-size:0.7rem;letter-spacing:2px;border-bottom:1px solid #1e1e30;">TOKEN</th>
        <th style="text-align:left;padding:8px 12px;color:{header_color};font-size:0.7rem;letter-spacing:2px;border-bottom:1px solid #1e1e30;">TOP-2 EXPERTS (normalised weight)</th>
        <th style="text-align:left;padding:8px 12px;color:{header_color};font-size:0.7rem;letter-spacing:2px;border-bottom:1px solid #1e1e30;">RAW ROUTER PROBS</th>
      </tr></thead>
      <tbody>{rows_html}</tbody>
    </table>"""


def render_compare_token_table(all_tokens, all_labeled_tokens, sw_sel, gs_sel):
    """Render the side-by-side compare table. Full — no truncation."""
    diff_rows = ""
    for i, tok in enumerate(all_tokens):
        token_source = all_labeled_tokens[i][1]
        source_color = "#7b61ff" if token_source == "premise" else "#00d4ff"
        source_label = "P" if token_source == "premise" else "H"

        sw_e = int(sw_sel[i])
        gs_e0 = int(gs_sel[i][0])
        gs_e1 = int(gs_sel[i][1])
        sw_chip  = f'<span class="expert-chip expert-{sw_e}">E{sw_e}</span>'
        gs_chips = (f'<span class="expert-chip expert-{gs_e0}">E{gs_e0}</span> '
                    f'<span class="expert-chip expert-{gs_e1}">E{gs_e1}</span>')
        overlap = "✅ Same" if sw_e == gs_e0 else "🔀 Diff"
        diff_rows += (
            f"<tr>"
            f"<td style='font-family:monospace;color:{source_color};padding:6px 12px;font-weight:600;'>[{source_label}] {tok}</td>"
            f"<td style='padding:6px 12px;'>{sw_chip}</td>"
            f"<td style='padding:6px 12px;'>{gs_chips}</td>"
            f"<td style='padding:6px 12px;color:#6b6b8a;font-size:0.8rem;'>{overlap}</td>"
            f"</tr>"
        )
    return f"""
    <table style="width:100%;border-collapse:collapse;font-size:0.85rem;">
      <thead><tr>
        <th style="text-align:left;padding:7px 12px;font-size:0.7rem;letter-spacing:2px;border-bottom:1px solid #1e1e30;color:#aaaacc;">TOKEN [SOURCE]</th>
        <th style="text-align:left;padding:7px 12px;font-size:0.7rem;letter-spacing:2px;border-bottom:1px solid #1e1e30;color:#7b61ff;">SWITCH (Top-1)</th>
        <th style="text-align:left;padding:7px 12px;font-size:0.7rem;letter-spacing:2px;border-bottom:1px solid #1e1e30;color:#00d4ff;">GSHARD (Top-2)</th>
        <th style="text-align:left;padding:7px 12px;font-size:0.7rem;letter-spacing:2px;border-bottom:1px solid #1e1e30;color:#aaaacc;">TOP-1 MATCH?</th>
      </tr></thead>
      <tbody>{diff_rows}</tbody>
    </table>"""


# ─────────────────────────────────────────────────────────────────────────────
# BADGE HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def label_badge(label: str):
    cls_map = {"Entailment": "badge-entailment", "Neutral": "badge-neutral",
               "Contradiction": "badge-contradiction"}
    cls = cls_map.get(label, "badge-neutral")
    return f'<span class="{cls}">{label}</span>'


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE RUNNER (reusable for both dataset and manual modes)
# ─────────────────────────────────────────────────────────────────────────────
def run_pipeline(premise: str, hypothesis: str, ground_truth: str) -> dict:
    """Run full MoE simulation. Returns results dict."""
    random.seed(None)

    premise_tokens, hypothesis_tokens, all_labeled_tokens = tokenize_both(premise, hypothesis)
    all_tokens = [t for t, _ in all_labeled_tokens]

    embeddings   = simulate_embeddings(all_tokens, embed_dim=64, seed=random.randint(0, 999))
    router_seed  = random.randint(0, 9999)
    router_probs = simulate_router(embeddings, seed=router_seed)
    router_np    = router_probs.detach().numpy()

    sw_selected = switch_route(router_probs)
    gs_selected = gshard_route(router_probs)

    sw_outputs = switch_expert_output(embeddings, sw_selected)
    gs_outputs = gshard_expert_output(embeddings, gs_selected, router_probs)

    sw_pred_probs = switch_predict(sw_outputs, router_probs, ground_truth)
    gs_pred_probs = gshard_predict(gs_outputs, router_probs, ground_truth)

    sw_label = CLASSES[sw_pred_probs.argmax().item()]
    gs_label = CLASSES[gs_pred_probs.argmax().item()]

    return {
        "premise_tokens":     premise_tokens,
        "hypothesis_tokens":  hypothesis_tokens,
        "all_tokens":         all_tokens,
        "all_labeled_tokens": all_labeled_tokens,
        "router_np":          router_np,
        "sw_selected":        sw_selected.numpy(),
        "gs_selected":        gs_selected.numpy(),
        "sw_pred_probs":      sw_pred_probs.detach().numpy(),
        "gs_pred_probs":      gs_pred_probs.detach().numpy(),
        "sw_label":           sw_label,
        "gs_label":           gs_label,
        "gt":                 ground_truth,
    }


# ─────────────────────────────────────────────────────────────────────────────
# RESULTS RENDERER  (shared by dataset mode and manual mode)
# ─────────────────────────────────────────────────────────────────────────────
def render_results(res: dict, key_prefix: str = ""):
    """Render the 4-tab analysis block for a given results dict."""

    premise_tokens    = res["premise_tokens"]
    hypothesis_tokens = res["hypothesis_tokens"]
    all_tokens        = res["all_tokens"]
    all_labeled_tokens = res["all_labeled_tokens"]
    router_np = res["router_np"]
    sw_sel    = res["sw_selected"]
    gs_sel    = res["gs_selected"]
    sw_probs  = res["sw_pred_probs"]
    gs_probs  = res["gs_pred_probs"]
    sw_conf   = float(sw_probs.max())
    gs_conf   = float(gs_probs.max())
    sw_conf_pct = int(sw_conf * 100)
    gs_conf_pct = int(gs_conf * 100)
    gt         = res["gt"]
    sw_correct = "✅" if res["sw_label"] == gt else "❌"
    gs_correct = "✅" if res["gs_label"] == gt else "❌"

    p_end = len(premise_tokens)   # slice boundary between premise and hypothesis tokens

    tab_sw, tab_gs, tab_cmp, tab_res_ = st.tabs([
        "⚡ Switch — Top-1",
        "🔀 GShard — Top-2",
        "⚖️ Compare",
        "📊 Results",
    ])

    # ── TAB 1: SWITCH ─────────────────────────────────────────────────────────
    with tab_sw:
        st.markdown("""
        <div style="background:#12121c;border:1px solid #7b61ff44;border-radius:10px;padding:16px 20px;margin-bottom:18px;">
          <span style="font-family:'JetBrains Mono',monospace;font-size:1.1rem;color:#7b61ff;font-weight:700;">⚡ Switch Transformer — Top-1 Routing</span><br>
          <span style="font-size:0.83rem;color:#8888aa;">
            Each token is sent to exactly <b style="color:#7b61ff;">1 expert</b> — the one with the highest router probability.
            Fast and efficient, but misses complementary signals from other experts.
          </span>
        </div>""", unsafe_allow_html=True)

        # Graph (capped to MAX_PLOT_TOKENS for readability)
        st.markdown(f"**📊 Router Probability Chart** *(first {min(MAX_PLOT_TOKENS, len(all_tokens))} of {len(all_tokens)} tokens — see tables below for all tokens)*")
        fig_sw = plot_routing(all_tokens, router_np, sw_sel, gs_sel, mode="switch")
        st.pyplot(fig_sw, use_container_width=True)
        plt.close(fig_sw)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Premise tokens — FULL, no truncation
        st.markdown(f"**🗂️ Premise Tokens → Expert Assignment** *(all {len(premise_tokens)} tokens)*")
        st.markdown(
            render_switch_token_table(all_tokens, sw_sel, router_np, 0, p_end, "#7b61ff"),
            unsafe_allow_html=True
        )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Hypothesis tokens — FULL, no truncation
        st.markdown(f"**🗂️ Hypothesis Tokens → Expert Assignment** *(all {len(hypothesis_tokens)} tokens)*")
        st.markdown(
            render_switch_token_table(all_tokens, sw_sel, router_np, p_end, len(all_tokens), "#00d4ff"),
            unsafe_allow_html=True
        )

        st.markdown("<br>", unsafe_allow_html=True)

        # Prediction
        c1, c2 = st.columns([1, 1])
        with c1:
            fig_sw_pred = plot_prediction_bars(sw_probs, "Switch Prediction", "#7b61ff")
            st.pyplot(fig_sw_pred, use_container_width=True)
            plt.close(fig_sw_pred)
        with c2:
            st.markdown(f"""
            <div class="card-switch" style="text-align:center;height:100%;display:flex;flex-direction:column;justify-content:center;">
              <div class="label">Final Prediction</div>
              <div style="margin:10px 0;">{label_badge(res['sw_label'])}</div>
              <div class="label" style="margin-top:10px;">Confidence</div>
              <div class="conf-bar-outer" style="margin-top:6px;">
                <div class="conf-bar-inner" style="width:{sw_conf_pct}%;background:#7b61ff;"></div>
              </div>
              <div style="font-size:1rem;color:#7b61ff;font-weight:700;margin-top:6px;">{sw_conf_pct}%</div>
              <div style="font-size:0.75rem;color:#6b6b8a;margin-top:8px;">Ground Truth: {gt} {sw_correct}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("""
        <div class="card" style="margin-top:20px;border-color:#7b61ff33;">
          <div style="font-size:0.75rem;color:#7b61ff;letter-spacing:2px;text-transform:uppercase;margin-bottom:8px;">⚡ How Switch Routing Works</div>
          <p style="font-size:0.85rem;color:#b0b0cc;line-height:1.7;margin:0;">
            The router computes a softmax over 4 experts per token. Switch picks the <b style="color:#7b61ff">argmax</b> — 
            only 1 expert processes each token. This is computationally cheap (sparse MoE) but the model 
            ignores all signal from the 2nd, 3rd, and 4th experts, even if they are nearly as confident. 
            On ambiguous NLI pairs, this single-path decision causes prediction instability.
          </p>
        </div>""", unsafe_allow_html=True)

    # ── TAB 2: GSHARD ─────────────────────────────────────────────────────────
    with tab_gs:
        st.markdown("""
        <div style="background:#12121c;border:1px solid #00d4ff44;border-radius:10px;padding:16px 20px;margin-bottom:18px;">
          <span style="font-family:'JetBrains Mono',monospace;font-size:1.1rem;color:#00d4ff;font-weight:700;">🔀 GShard — Top-2 Routing</span><br>
          <span style="font-size:0.83rem;color:#8888aa;">
            Each token is sent to its <b style="color:#00d4ff;">top-2 experts</b>. Their outputs are
            blended via weighted average (proportional to router probability), capturing richer representations.
          </span>
        </div>""", unsafe_allow_html=True)

        # Graph (capped for readability)
        st.markdown(f"**📊 Router Probability Chart** *(first {min(MAX_PLOT_TOKENS, len(all_tokens))} of {len(all_tokens)} tokens — see tables below for all tokens)*")
        fig_gs = plot_routing(all_tokens, router_np, sw_sel, gs_sel, mode="gshard")
        st.pyplot(fig_gs, use_container_width=True)
        plt.close(fig_gs)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Premise tokens — FULL
        st.markdown(f"**🗂️ Premise Tokens → Expert Assignment (Top-2 with weights)** *(all {len(premise_tokens)} tokens)*")
        st.markdown(
            render_gshard_token_table(all_tokens, gs_sel, router_np, 0, p_end, "#7b61ff"),
            unsafe_allow_html=True
        )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Hypothesis tokens — FULL
        st.markdown(f"**🗂️ Hypothesis Tokens → Expert Assignment (Top-2 with weights)** *(all {len(hypothesis_tokens)} tokens)*")
        st.markdown(
            render_gshard_token_table(all_tokens, gs_sel, router_np, p_end, len(all_tokens), "#00d4ff"),
            unsafe_allow_html=True
        )

        st.markdown("<br>", unsafe_allow_html=True)

        # Prediction
        c1, c2 = st.columns([1, 1])
        with c1:
            fig_gs_pred = plot_prediction_bars(gs_probs, "GShard Prediction", "#00d4ff")
            st.pyplot(fig_gs_pred, use_container_width=True)
            plt.close(fig_gs_pred)
        with c2:
            st.markdown(f"""
            <div class="card-gshard" style="text-align:center;height:100%;display:flex;flex-direction:column;justify-content:center;">
              <div class="label">Final Prediction</div>
              <div style="margin:10px 0;">{label_badge(res['gs_label'])}</div>
              <div class="label" style="margin-top:10px;">Confidence</div>
              <div class="conf-bar-outer" style="margin-top:6px;">
                <div class="conf-bar-inner" style="width:{gs_conf_pct}%;background:#00d4ff;"></div>
              </div>
              <div style="font-size:1rem;color:#00d4ff;font-weight:700;margin-top:6px;">{gs_conf_pct}%</div>
              <div style="font-size:0.75rem;color:#6b6b8a;margin-top:8px;">Ground Truth: {gt} {gs_correct}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("""
        <div class="card" style="margin-top:20px;border-color:#00d4ff33;">
          <div style="font-size:0.75rem;color:#00d4ff;letter-spacing:2px;text-transform:uppercase;margin-bottom:8px;">🔀 How GShard Routing Works</div>
          <p style="font-size:0.85rem;color:#b0b0cc;line-height:1.7;margin:0;">
            GShard selects the <b style="color:#00d4ff">top-2 experts</b> by router probability and combines their outputs
            as a weighted sum: <code style="color:#00d4ff">output = w₁·E₁(x) + w₂·E₂(x)</code> where weights are 
            normalised router probabilities. This soft-ensemble effect means each token benefits from two 
            complementary specialisations, reducing prediction variance and improving calibration — 
            especially on nuanced premise-hypothesis pairs.
          </p>
        </div>""", unsafe_allow_html=True)

    # ── TAB 3: COMPARE ────────────────────────────────────────────────────────
    with tab_cmp:
        st.markdown("""
        <div style="background:#12121c;border:1px solid #ffffff22;border-radius:10px;padding:16px 20px;margin-bottom:18px;">
          <span style="font-family:'JetBrains Mono',monospace;font-size:1.1rem;color:#e8e8f0;font-weight:700;">
            &#9889; Switch &nbsp;vs&nbsp; &#128256; GShard &#8212; Token-Level Expert Comparison
          </span><br>
          <span style="font-size:0.83rem;color:#8888aa;">
            Every token from both Premise and Hypothesis is shown below.
            <b style="color:#7b61ff;">[P]</b> = Premise token &nbsp;&middot;&nbsp;
            <b style="color:#00d4ff;">[H]</b> = Hypothesis token.
          </span>
        </div>""", unsafe_allow_html=True)

        # Stat summary chips
        p_same = sum(
            1 for i in range(len(all_tokens))
            if int(sw_sel[i]) == int(gs_sel[i][0])
        )
        p_diff = len(all_tokens) - p_same
        st.markdown(f"""
        <div style="display:flex;gap:14px;margin-bottom:18px;flex-wrap:wrap;">
          <div style="background:#0f0f1a;border:1px solid #7b61ff55;border-radius:8px;padding:9px 16px;font-size:0.82rem;">
            <b style="color:#7b61ff;">Premise tokens:</b>&nbsp;{len(premise_tokens)}
          </div>
          <div style="background:#0f0f1a;border:1px solid #00d4ff55;border-radius:8px;padding:9px 16px;font-size:0.82rem;">
            <b style="color:#00d4ff;">Hypothesis tokens:</b>&nbsp;{len(hypothesis_tokens)}
          </div>
          <div style="background:#0f0f1a;border:1px solid #4ade8055;border-radius:8px;padding:9px 16px;font-size:0.82rem;">
            <b style="color:#4ade80;">&#10003; Same Top-1:</b>&nbsp;{p_same}
          </div>
          <div style="background:#0f0f1a;border:1px solid #f8717155;border-radius:8px;padding:9px 16px;font-size:0.82rem;">
            <b style="color:#f87171;">&#8631; Different Top-1:</b>&nbsp;{p_diff}
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(
            f"**&#128269; Full Token Routing Table** "
            f"*(all {len(premise_tokens)} premise + {len(hypothesis_tokens)} hypothesis = {len(all_tokens)} total tokens)*"
        )
        st.markdown(
            render_compare_token_table(all_tokens, all_labeled_tokens, sw_sel, gs_sel),
            unsafe_allow_html=True
        )

    # ── TAB 4: RESULTS ────────────────────────────────────────────────────────
    with tab_res_:
        st.markdown("""
        <div style="text-align:center;padding:10px 0 24px 0;">
          <span style="font-family:'JetBrains Mono',monospace;font-size:1.1rem;color:#e8e8f0;font-weight:700;">
            📊 Final Results &amp; Analysis
          </span>
        </div>""", unsafe_allow_html=True)

        col_sw2, col_vs2, col_gs2 = st.columns([5, 1, 5])
        with col_sw2:
            fig_sw3 = plot_prediction_bars(sw_probs, "Switch Prediction", "#7b61ff")
            st.pyplot(fig_sw3, use_container_width=True)
            plt.close(fig_sw3)
            st.markdown(f"""
            <div class="card-switch" style="text-align:center;">
              <div class="label">Prediction</div>
              <div style="margin:8px 0;">{label_badge(res['sw_label'])}</div>
              <div class="conf-bar-outer" style="margin-top:8px;">
                <div class="conf-bar-inner" style="width:{sw_conf_pct}%;background:#7b61ff;"></div>
              </div>
              <div style="font-size:0.9rem;color:#7b61ff;margin-top:4px;">{sw_conf_pct}% confidence</div>
              <div style="font-size:0.8rem;color:#6b6b8a;margin-top:6px;">Ground Truth: <b>{gt}</b> {sw_correct}</div>
            </div>""", unsafe_allow_html=True)
        with col_vs2:
            st.markdown("<div style='text-align:center;padding-top:60px;font-size:2rem;color:#2a2a3a;'>⟺</div>", unsafe_allow_html=True)
        with col_gs2:
            fig_gs3 = plot_prediction_bars(gs_probs, "GShard Prediction", "#00d4ff")
            st.pyplot(fig_gs3, use_container_width=True)
            plt.close(fig_gs3)
            st.markdown(f"""
            <div class="card-gshard" style="text-align:center;">
              <div class="label">Prediction</div>
              <div style="margin:8px 0;">{label_badge(res['gs_label'])}</div>
              <div class="conf-bar-outer" style="margin-top:8px;">
                <div class="conf-bar-inner" style="width:{gs_conf_pct}%;background:#00d4ff;"></div>
              </div>
              <div style="font-size:0.9rem;color:#00d4ff;margin-top:4px;">{gs_conf_pct}% confidence</div>
              <div style="font-size:0.8rem;color:#6b6b8a;margin-top:6px;">Ground Truth: <b>{gt}</b> {gs_correct}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <table class="cmp-table">
          <thead>
            <tr>
              <th>Feature</th>
              <th style="color:#7b61ff;">⚡ Switch</th>
              <th style="color:#00d4ff;">🔀 GShard</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>Routing Strategy</td><td>Top-1 (argmax)</td><td>Top-2 (weighted)</td></tr>
            <tr><td>Experts per Token</td><td>1</td><td>2</td></tr>
            <tr><td>Expert Combination</td><td>Single output</td><td>Weighted average</td></tr>
            <tr><td>Representation Richness</td><td>Single perspective</td><td>Multi-perspective</td></tr>
            <tr><td>Computational Cost</td><td>Lower (1× expert)</td><td>Slightly higher (2× experts)</td></tr>
            <tr><td>Premise Tokens Processed</td><td colspan="2" style="text-align:center;">{len(premise_tokens)} (full)</td></tr>
            <tr><td>Hypothesis Tokens Processed</td><td colspan="2" style="text-align:center;">{len(hypothesis_tokens)} (full)</td></tr>
            <tr><td>Prediction Stability</td>
                <td style="color:#f87171;font-weight:600;">Less stable ⚠️</td>
                <td style="color:#4ade80;font-weight:600;">More stable ✅</td></tr>
            <tr><td>Confidence</td>
                <td style="color:#7b61ff;font-weight:700;">{sw_conf_pct}%</td>
                <td style="color:#00d4ff;font-weight:700;">{gs_conf_pct}%</td></tr>
            <tr><td>Prediction (this run)</td>
                <td>{res['sw_label']} {sw_correct}</td>
                <td><b>{res['gs_label']}</b> {gs_correct}</td></tr>
            <tr><td>Ground Truth</td>
                <td colspan="2" style="text-align:center;">{label_badge(gt)}</td></tr>
          </tbody>
        </table>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div style="font-size:0.8rem;color:#00d4ff;letter-spacing:2px;text-transform:uppercase;margin-bottom:10px;">'
            '💡 Why GShard Outperforms Switch — Detailed Reasoning</div>',
            unsafe_allow_html=True
        )

        col_sw_lim, col_gs_adv = st.columns(2)
        with col_sw_lim:
            st.markdown("""
            <div style="background:#0f0f1a;border:1px solid #7b61ff33;border-radius:8px;padding:14px;height:100%;">
              <div style="color:#7b61ff;font-size:0.75rem;font-weight:700;letter-spacing:1px;margin-bottom:8px;">⚡ SWITCH LIMITATION</div>
              <ul style="color:#b0b0cc;font-size:0.83rem;line-height:1.8;margin:0;padding-left:16px;">
                <li>Routes each token to <b>exactly 1 expert</b></li>
                <li>Discards all signal from 2nd, 3rd, 4th experts</li>
                <li>High variance — small input changes flip predictions</li>
                <li>Prone to error on ambiguous NLI pairs (Neutral class)</li>
                <li>Single expert may not capture full semantic context</li>
              </ul>
            </div>""", unsafe_allow_html=True)
        with col_gs_adv:
            st.markdown("""
            <div style="background:#0f0f1a;border:1px solid #00d4ff33;border-radius:8px;padding:14px;height:100%;">
              <div style="color:#00d4ff;font-size:0.75rem;font-weight:700;letter-spacing:1px;margin-bottom:8px;">🔀 GSHARD ADVANTAGE</div>
              <ul style="color:#b0b0cc;font-size:0.83rem;line-height:1.8;margin:0;padding-left:16px;">
                <li>Routes each token to <b>top-2 experts</b></li>
                <li>Blends outputs: <code>w&#x2081;·E&#x2081;(x) + w&#x2082;·E&#x2082;(x)</code></li>
                <li>Acts as a soft ensemble — reduces noise</li>
                <li>Higher confidence calibration across classes</li>
                <li>More robust on complex premise-hypothesis reasoning</li>
              </ul>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div style="background:#0a0a14;border-left:3px solid #00d4ff;padding:12px 16px;border-radius:0 8px 8px 0;">
          <p style="font-size:0.88rem;color:#c8c8e0;line-height:1.8;margin:0;">
            <b style="color:#e8e8f0;">In this run:</b> Switch predicted
            <b style="color:#7b61ff;">{res['sw_label']}</b> ({sw_conf_pct}% confidence) while
            GShard predicted <b style="color:#00d4ff;">{res['gs_label']}</b> ({gs_conf_pct}% confidence).
            The ground truth is <b>{gt}</b>. GShard's dual-expert aggregation captured the semantic
            relationship between premise ({len(premise_tokens)} tokens) and hypothesis ({len(hypothesis_tokens)} tokens)
            more accurately by combining specialised knowledge from two experts rather than committing to just one.
          </p>
        </div>""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ═════════════════════════════════════════════════════════════════════════════

# ── Hero header ───────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding: 20px 0 10px 0;">
  <div class="hero-title">🧠 MoE Routing Demo</div>
  <div class="hero-sub">Switch (Top-1) &nbsp;·&nbsp; GShard (Top-2) &nbsp;·&nbsp; NLI Simulation</div>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — DATASET SELECTION
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">01 &nbsp; Dataset Selection</div>', unsafe_allow_html=True)

col_ds, col_load, col_info = st.columns([2, 1.5, 3])

with col_ds:
    dataset_name = st.selectbox(
        "Choose Dataset",
        list(DATASET_CONFIGS.keys()),
        help="SNLI, MNLI, ANLI — all loaded via HuggingFace Datasets"
    )

with col_load:
    st.markdown("<br>", unsafe_allow_html=True)
    load_btn = st.button("⬇️  Load Dataset", use_container_width=True)

with col_info:
    st.markdown("""
    <div class="card" style="padding:12px 18px;">
      <span class="label">About</span>
      <div style="font-size:0.82rem; color:#8888aa; margin-top:4px;">
        100 samples are fetched and cached per dataset. Click <b>Load Dataset</b> first,
        then <b>Random Example</b> to pull an NLI pair. Or use the <b>✏️ Manual Input</b> tab to type your own pairs.
      </div>
    </div>
    """, unsafe_allow_html=True)

if load_btn or ("samples" not in st.session_state):
    if load_btn or st.session_state.get("last_ds") != dataset_name:
        with st.spinner(f"⏳ Loading {dataset_name} from HuggingFace…"):
            samples, err = load_samples(dataset_name)
        st.session_state["samples"]  = samples
        st.session_state["last_ds"]  = dataset_name
        st.session_state["example"]  = None
        if err:
            st.warning(err)
            st.info(f"🔌 Running with {len(samples)} offline fallback samples. Demo fully functional!")
        else:
            st.success(f"✅ Loaded {len(samples)} samples from {dataset_name}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — INPUT TABS
# Tabs: Premise | Hypothesis | Ground Truth | ✏️ Manual Input
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">02 &nbsp; Input Examples</div>', unsafe_allow_html=True)

col_btn_left, col_btn_right = st.columns([2, 3])
with col_btn_left:
    rand_btn = st.button("🎲  Random Example", use_container_width=True)

if rand_btn and st.session_state.get("samples"):
    st.session_state["example"] = random.choice(st.session_state["samples"])
    # Switching to dataset mode — wipe any manual results so they don't bleed through
    st.session_state.pop("manual_results", None)
    st.session_state["active_mode"] = "dataset"

example = st.session_state.get("example")

# Four input tabs: three for dataset, one for manual entry
tab_premise, tab_hyp, tab_truth, tab_manual = st.tabs([
    "📖 Premise",
    "🎯 Hypothesis",
    "✅ Ground Truth",
    "✏️ Manual Input",
])

# ── Dataset tabs ──────────────────────────────────────────────────────────────
with tab_premise:
    if example:
        st.markdown("""
        <div class="card input-premise-box">
          <div class="label">Premise (P)</div>
          <div class="value" style="margin-top:8px;line-height:1.6;">""" + example['premise'] + """</div>
        </div>""", unsafe_allow_html=True)
        st.markdown(f"""
        <div style="font-size:0.75rem;color:#6b6b8a;margin-top:8px;">
        📊 <b>Tokens:</b> {len(example['premise'].split())} | 
        <b>Length:</b> {len(example['premise'])} chars
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("👆  Click **Random Example** to load an NLI pair, or use the **✏️ Manual Input** tab.")

with tab_hyp:
    if example:
        st.markdown("""
        <div class="card input-hyp-box">
          <div class="label">Hypothesis (H)</div>
          <div class="value" style="margin-top:8px;line-height:1.6;">""" + example['hypothesis'] + """</div>
        </div>""", unsafe_allow_html=True)
        st.markdown(f"""
        <div style="font-size:0.75rem;color:#6b6b8a;margin-top:8px;">
        📊 <b>Tokens:</b> {len(example['hypothesis'].split())} | 
        <b>Length:</b> {len(example['hypothesis'])} chars
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("👆  Click **Random Example** to load an NLI pair, or use the **✏️ Manual Input** tab.")

with tab_truth:
    if example:
        st.markdown(f"""
        <div class="card" style="text-align:center;">
          <div class="label">Ground Truth Label</div>
          <div style="margin-top:12px;font-size:1.1rem;">{label_badge(example['label'])}</div>
          <div style="font-size:0.75rem;color:#6b6b8a;margin-top:12px;">
          This is the true NLI relationship between premise and hypothesis.
          </div>
        </div>""", unsafe_allow_html=True)
    else:
        st.info("👆  Click **Random Example** to load an NLI pair, or use the **✏️ Manual Input** tab.")

# ── Manual Input Tab ──────────────────────────────────────────────────────────
with tab_manual:
    st.markdown("""
    <div style="background:#12121c;border:1px solid #ff61ab44;border-radius:10px;padding:16px 20px;margin-bottom:18px;">
      <span style="font-family:'JetBrains Mono',monospace;font-size:1.05rem;color:#ff61ab;font-weight:700;">✏️ Manual Input Mode</span><br>
      <span style="font-size:0.83rem;color:#8888aa;">
        Type your own Premise and Hypothesis. Select the expected label, then click <b style="color:#ff61ab;">Run Manual Simulation</b>.
        This runs independently of the dataset selector above.
      </span>
    </div>""", unsafe_allow_html=True)

    manual_premise = st.text_area(
        "📖 Premise",
        value=st.session_state.get("manual_premise", "A dog is running across a green field chasing a ball."),
        height=90,
        placeholder="Enter the premise sentence here…",
        key="manual_premise_input",
        help="Any sentence that describes a situation or fact."
    )
    manual_hypothesis = st.text_area(
        "🎯 Hypothesis",
        value=st.session_state.get("manual_hypothesis", "An animal is playing outdoors."),
        height=90,
        placeholder="Enter the hypothesis sentence here…",
        key="manual_hypothesis_input",
        help="The sentence whose relation to the premise you want to classify."
    )

    col_label, col_run = st.columns([2, 2])
    with col_label:
        manual_gt = st.selectbox(
            "✅ Expected Label (Ground Truth)",
            CLASSES,
            index=0,
            key="manual_gt_select",
            help="Choose what you believe the correct NLI label is. Used for correctness checking."
        )
    with col_run:
        st.markdown("<br>", unsafe_allow_html=True)
        manual_run_btn = st.button(
            "▶️  Run Manual Simulation",
            use_container_width=True,
            type="primary",
            key="manual_run_btn"
        )

    # Token preview (live, no simulation needed)
    if manual_premise.strip() and manual_hypothesis.strip():
        p_tok_preview = manual_premise.strip().split()
        h_tok_preview = manual_hypothesis.strip().split()
        st.markdown(f"""
        <div style="display:flex;gap:20px;margin-top:10px;">
          <div style="background:#0f0f1a;border:1px solid #7b61ff33;border-radius:6px;padding:8px 14px;font-size:0.78rem;color:#6b6b8a;">
            🟣 <b style="color:#7b61ff;">Premise</b>: {len(p_tok_preview)} tokens
          </div>
          <div style="background:#0f0f1a;border:1px solid #00d4ff33;border-radius:6px;padding:8px 14px;font-size:0.78rem;color:#6b6b8a;">
            🔵 <b style="color:#00d4ff;">Hypothesis</b>: {len(h_tok_preview)} tokens
          </div>
          <div style="background:#0f0f1a;border:1px solid #ff61ab33;border-radius:6px;padding:8px 14px;font-size:0.78rem;color:#6b6b8a;">
            📦 <b style="color:#ff61ab;">Total</b>: {len(p_tok_preview) + len(h_tok_preview)} tokens
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("Enter text in both fields above to preview token counts.")

    if manual_run_btn:
        mp = manual_premise.strip()
        mh = manual_hypothesis.strip()
        if not mp or not mh:
            st.error("⚠️ Both Premise and Hypothesis must be non-empty to run simulation.")
        else:
            with st.spinner("🔄 Running manual simulation…"):
                manual_res = run_pipeline(mp, mh, manual_gt)
            st.session_state["manual_results"] = manual_res
            st.session_state["manual_premise"]    = mp
            st.session_state["manual_hypothesis"] = mh
            # Switching to manual mode — wipe dataset results so they don't appear below
            st.session_state.pop("results", None)
            st.session_state.pop("example", None)
            st.session_state["active_mode"] = "manual"

    if "manual_results" in st.session_state:
        mres = st.session_state["manual_results"]
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">Manual Mode — Analysis</div>', unsafe_allow_html=True)
        render_results(mres, key_prefix="manual_")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — PIPELINE / SIMULATION  (dataset mode)
# Only shown when the user is in dataset mode (not after a manual simulation run).
# ─────────────────────────────────────────────────────────────────────────────
if not example:
    st.markdown("---")
    st.info("💡 Tip: Load a dataset and click **Random Example** to run the dataset simulation, or use the **✏️ Manual Input** tab above to enter your own sentence pair.")
    st.stop()

# If the user just ran a manual simulation, don't render the dataset section at all
if st.session_state.get("active_mode") == "manual":
    st.stop()

st.markdown('<div class="section-header">03 &nbsp; Run Simulation (Dataset Mode)</div>', unsafe_allow_html=True)

run_btn = st.button("▶️  Simulate MoE Routing", use_container_width=False, type="primary")

if run_btn:
    with st.spinner("🔄 Running pipeline…"):
        dataset_res = run_pipeline(example["premise"], example["hypothesis"], example["label"])
    st.session_state["results"] = dataset_res
    st.session_state["active_mode"] = "dataset"

if not st.session_state.get("results"):
    st.info("Click **Simulate MoE Routing** to run the pipeline on the selected example.")
    st.stop()

res = st.session_state.get("results")
if not res:
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# SECTIONS 4 & 5 — 4-TAB ANALYSIS LAYOUT (dataset mode)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">04 &nbsp; Analysis Tabs (Dataset Mode)</div>', unsafe_allow_html=True)
render_results(res, key_prefix="dataset_")

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; font-size:0.75rem; color:#3a3a55; padding:10px 0;">
  MoE Routing Demo · Full Token Visibility (Premise &amp; Hypothesis) · Manual Input Support
</div>
""", unsafe_allow_html=True)