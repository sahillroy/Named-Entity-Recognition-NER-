from transformers import pipeline
import gradio as gr
import pandas as pd

# ─── Model ────────────────────────────────────────────────────────────────────
ner_pipeline = pipeline(
    "ner",
    model="dbmdz/bert-large-cased-finetuned-conll03-english",
    aggregation_strategy="first"   # "first" is more stable than "simple"
)

# ─── Entity config ─────────────────────────────────────────────────────────────
ENTITY_COLORS = {
    "PER":  "#16a34a",
    "ORG":  "#2563eb",
    "LOC":  "#9333ea",
    "MISC": "#ea580c",
}

ENTITY_LABELS = {
    "PER":  ("👤", "Persons"),
    "ORG":  ("🏢", "Organizations"),
    "LOC":  ("📍", "Locations"),
    "MISC": ("🔍", "Misc"),
}

# ─── Helpers ───────────────────────────────────────────────────────────────────

def build_highlighted_html(text: str, entities: list) -> str:
    """
    Rebuild text with coloured <span> badges using character offsets.
    Entities must be sorted by 'start'. Overlapping spans are skipped.
    """
    parts = []
    cursor = 0

    for ent in entities:
        start, end = ent["start"], ent["end"]

        if start < cursor:          # skip overlapping / already covered spans
            continue

        # plain text before this entity
        if start > cursor:
            parts.append(f"<span>{text[cursor:start]}</span>")

        label  = ent["entity_group"]
        color  = ENTITY_COLORS.get(label, "#64748b")
        word   = text[start:end]    # use offsets, NOT ent["word"] (may have ##)

        parts.append(
            f'<span style="'
            f'background:{color};'
            f'color:#fff;'
            f'padding:3px 8px;'
            f'border-radius:6px;'
            f'margin:0 2px;'
            f'font-weight:600;'
            f'font-size:0.95em;'
            f'white-space:nowrap;'
            f'">'
            f'{word}'
            f'<sup style="font-size:0.7em;opacity:0.85;margin-left:4px;">'
            f'{label}'
            f'</sup>'
            f'</span>'
        )
        cursor = end

    # remaining plain text
    if cursor < len(text):
        parts.append(f"<span>{text[cursor:]}</span>")

    return (
        '<div style="'
        'background:#1e293b;'
        'color:#e2e8f0;'
        'padding:20px;'
        'border-radius:12px;'
        'line-height:2.2;'
        'font-size:1.05em;'
        'border:1px solid #334155;'
        '">'
        + "".join(parts)
        + "</div>"
    )


def build_summary_html(counts: dict, total: int) -> str:
    cards = []
    for tag, (icon, label) in ENTITY_LABELS.items():
        color = ENTITY_COLORS[tag]
        n     = counts.get(tag, 0)
        cards.append(
            f'<div style="'
            f'background:{color};'
            f'padding:14px 18px;'
            f'border-radius:14px;'
            f'min-width:110px;'
            f'text-align:center;'
            f'color:#fff;'
            f'box-shadow:0 4px 14px rgba(0,0,0,0.35);'
            f'">'
            f'<div style="font-size:1.8em;font-weight:700;">{n}</div>'
            f'<div style="font-size:0.85em;margin-top:4px;">{icon} {label}</div>'
            f'</div>'
        )

    cards_html = "\n".join(cards)
    return (
        f'<div style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:8px;">'
        f'{cards_html}'
        f'</div>'
        f'<p style="color:#94a3b8;margin:6px 0 0;">🔍 <b>{total}</b> entities detected</p>'
    )

# ─── Main function ─────────────────────────────────────────────────────────────

def recognize_entities(text: str):
    if not text.strip():
        return (
            "<p style='color:#f59e0b;'>⚠️ Please enter some text.</p>",
            pd.DataFrame(columns=["Entity", "Type", "Confidence"]),
            "",
        )

    raw = ner_pipeline(text)

    if not raw:
        return (
            "<p style='color:#ef4444;'>❌ No entities found in this text.</p>",
            pd.DataFrame(columns=["Entity", "Type", "Confidence"]),
            f"<div style='color:#94a3b8;padding:16px;'>{text}</div>",
        )

    # Sort by position (required for offset-based highlighting)
    entities = sorted(raw, key=lambda e: e["start"])

    # ── Table (deduplicated by entity text + label) ──────────────────────────
    seen   = set()
    rows   = []
    counts = {k: 0 for k in ENTITY_LABELS}

    for ent in entities:
        label  = ent["entity_group"]
        word   = text[ent["start"]:ent["end"]]   # authoritative text from offsets
        score  = round(ent["score"], 4)
        key    = (word.lower(), label)

        counts[label] = counts.get(label, 0) + 1

        if key not in seen:
            seen.add(key)
            rows.append({
                "Entity":     word,
                "Type":       label,
                "Confidence": f"{score * 100:.1f}%",
            })

    dataframe = pd.DataFrame(rows)

    summary_html    = build_summary_html(counts, len(entities))
    highlighted_html = build_highlighted_html(text, entities)

    return summary_html, dataframe, highlighted_html


# ─── CSS ───────────────────────────────────────────────────────────────────────
custom_css = """
body { background: #020617; }

.gradio-container {
    background: linear-gradient(135deg, #020617, #0f172a);
    color: white;
    font-family: 'Segoe UI', sans-serif;
}

textarea {
    background: #1e293b !important;
    color: white !important;
    border-radius: 12px !important;
    font-size: 16px !important;
    border: 1px solid #334155 !important;
}

table { border-radius: 12px; overflow: hidden; }

button {
    border-radius: 10px !important;
    transition: transform 0.2s, box-shadow 0.2s;
    font-size: 16px !important;
}

button:hover {
    transform: scale(1.03);
    box-shadow: 0 4px 20px rgba(99,102,241,0.4);
}

footer { visibility: hidden; }
h1, h2, h3 { color: white; }
.gr-box { border-radius: 14px !important; }
"""

# ─── UI ────────────────────────────────────────────────────────────────────────
with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as demo:

    gr.Markdown(
        """
        # 🚀 Named Entity Recognition
        Detects **Persons · Organizations · Locations · Misc** entities using
        BERT fine-tuned on CoNLL-2003.
        """
    )

    with gr.Row(equal_height=True):

        # ── Input column ────────────────────────────────────────────────────
        with gr.Column(scale=1):
            text_input = gr.Textbox(
                label="📝 Enter Text",
                placeholder="Type or paste any English text here…",
                lines=10,
            )

            gr.Examples(
                examples=[
                    ["Elon Musk founded SpaceX in Hawthorne, California in 2002."],
                    ["Google hired Sundar Pichai as its CEO in 2015."],
                    ["Barack Obama visited New Delhi and met Narendra Modi."],
                    ["Microsoft acquired LinkedIn for $26 billion in 2016."],
                    ["Emmanuel Macron welcomed leaders at the Élysée Palace in Paris."],
                ],
                inputs=text_input,
            )

            submit_btn = gr.Button("🔍 Detect Entities", variant="primary")

        # ── Output column ───────────────────────────────────────────────────
        with gr.Column(scale=1):
            summary_output = gr.HTML(label="📊 Summary")

            table_output = gr.Dataframe(
                headers=["Entity", "Type", "Confidence"],
                interactive=False,
                wrap=True,
            )

    highlighted_output = gr.HTML(label="✨ Highlighted Text")

    submit_btn.click(
        fn=recognize_entities,
        inputs=text_input,
        outputs=[summary_output, table_output, highlighted_output],
        show_progress=True,
    )

demo.launch()
