---
title: Named Entity Recognition (NER)

colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: "4.0.0"
app_file: app.py
pinned: false
license: mit
---

#  Named Entity Recognition (NER)

A powerful **Named Entity Recognition** app built with 🤗 Transformers and Gradio. Paste any English text and instantly detect named entities — highlighted and summarised in a clean dark-themed UI.

---

##  Features

-  **Person** — Detects names of real people (e.g. *Elon Musk*, *Barack Obama*)
-  **Organization** — Identifies companies, institutions (e.g. *Google*, *NASA*)
-  **Location** — Finds cities, countries, landmarks (e.g. *Paris*, *California*)
-  **Miscellaneous** — Catches other notable entities (nationalities, events, etc.)
-  **Highlighted output** — Each entity is colour-coded inline in the original text
-  **Summary cards** — Quick count of each entity type
-  **Confidence table** — Deduplicated entity list with confidence scores

---

##  Model

| Property | Value |
|---|---|
| Model | [`dbmdz/bert-large-cased-finetuned-conll03-english`](https://huggingface.co/dbmdz/bert-large-cased-finetuned-conll03-english) |
| Architecture | BERT Large (cased) |
| Training data | CoNLL-2003 NER dataset |
| Aggregation | `first` strategy (stable multi-token grouping) |
| Entity types | PER · ORG · LOC · MISC |

---

##  How to Use

1. Type or paste English text in the input box  
2. Click ** Detect Entities**  
3. View the summary cards, confidence table, and highlighted text  

Try one of the built-in examples to get started instantly.

---

##  Tech Stack

| Library | Purpose |
|---|---|
| `transformers` | BERT NER pipeline |
| `gradio` | Web UI |
| `pandas` | Entity results table |
| `torch` | Model inference backend |

---

##  Run Locally

```bash
# 1. Clone the repo
git clone https://huggingface.co/spaces/sahillroy/Named-Entity-Recognition
cd <your-space-name>

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch
python app.py
```

The app will be available at `http://localhost:7860`.

---

##  File Structure

```
├── app.py              # Main Gradio application
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

##  Requirements

```
transformers
torch
gradio
pandas
```

---

##  Limitations

- Works best on **English text** — other languages may produce inaccurate results
- Very short or highly informal text (slang, abbreviations) may reduce accuracy
- The model may occasionally misclassify entities in ambiguous contexts

---

##  License

This project is licensed under the **MIT License** — feel free to fork, modify, and build on it.

---

##  Acknowledgements

- [dbmdz](https://huggingface.co/dbmdz) for the fine-tuned BERT NER model
- [Hugging Face](https://huggingface.co) for the Transformers library and Spaces platform
- [Gradio](https://gradio.app) for the UI framework
