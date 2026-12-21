# Multi-University Helpdesk

A question-answering assistant for students of the University of Azad Jammu and Kashmir (UAJK) and the National University of Sciences and Technology (NUST). It finds the most relevant record using semantic search and shows the answer with its source link.

> This is an independent prototype, not an official service of UAJK or NUST. Always confirm fees, deadlines and rules on the official source.

## Features

- Covers admissions, fees, examinations, academic calendar, scholarships, attendance rules, degree requirements and hostel information
- Filters by university and category
- Shows the source link with each answer
- Returns an "unsupported" message when no sufficiently relevant record is found

## Technology

- Python, Pandas, Streamlit
- Sentence Transformers (`all-MiniLM-L6-v2`, 384 dimensions)
- FAISS (`IndexFlatIP` with normalized vectors)

Answers come from stored records. The app does not use a generative language model.

## Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit application |
| `Multi_University_Helpdesk_Final_Dataset.csv` | Question-and-answer dataset |
| `rag_documents.json` | Searchable text documents |
| `rag_metadata.json` | Record metadata |
| `university_helpdesk_faiss.index` | Vector index |
| `requirements.txt` | Python dependencies |

Keep the data and index files in the same folder as `app.py`.

## Setup (Windows, Command Prompt)

```bat
cd /d G:\Multi_University_Helpdesk_App
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

If you already have a `venv` folder, skip the `python -m venv venv` line.

The first run downloads the embedding model, so you need an internet connection.

### Optional: store the model cache on G:

Run this before starting the app if drive C: is low on space:

```bat
set HF_HOME=G:\HuggingFace_Cache
```

## Run

```bat
streamlit run app.py
```

Then open the address shown in the terminal, usually http://localhost:8501.

## Evaluation (prototype stage)

| Test | Result |
|---|---|
| 16 predefined questions | Top-1 100%, Hit@5 100%, MRR 1.0 |
| 10 rephrased questions, search only | Top-1 70%, Hit@5 100% |
| 10 rephrased questions, with relevance filter | 10/10 correct |
| 6 final selection checks | 6/6 correct |

These are small, prepared test sets. Testing on more unseen questions is planned.

## Current status

The retrieval pipeline is built. End-to-end browser testing of the app is the next step.

## Roadmap

- Add more verified records
- Add Urdu support
- Schedule checks for outdated information
- Collect user feedback
