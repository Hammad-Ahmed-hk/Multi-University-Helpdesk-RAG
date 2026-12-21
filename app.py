import json
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer


# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="University Helpdesk | Student Support",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Professional education palette: navy, teal, soft blue and warm white.
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --navy: #142B45;
        --navy-2: #1D3B5B;
        --teal: #0F766E;
        --teal-light: #E6F4F1;
        --sky: #EAF2FA;
        --ink: #203247;
        --muted: #68788A;
        --line: #E2E8F0;
        --paper: #F7F9FC;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: var(--ink);
    }
    .stApp { background: var(--paper); }
    [data-testid="stHeader"] { background: rgba(247,249,252,0.92); }
    [data-testid="stSidebar"] {
        background: #F0F4F8;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div { padding-top: 1.4rem; }
    h1, h2, h3 {
        font-family: 'Manrope', sans-serif !important;
        color: var(--navy) !important;
        letter-spacing: -0.025em;
    }
    .brand-row {
        display:flex; align-items:center; gap:12px; margin-bottom: 1.4rem;
    }
    .brand-mark {
        width:44px; height:44px; border-radius:13px;
        display:flex; align-items:center; justify-content:center;
        color:white; font-size:22px;
        background:linear-gradient(145deg, var(--navy), var(--teal));
        box-shadow:0 7px 18px rgba(20,43,69,.16);
    }
    .brand-name { font:800 17px 'Manrope',sans-serif; color:var(--navy); line-height:1.2; }
    .brand-sub { color:var(--muted); font-size:11px; margin-top:3px; }
    .hero {
        background: linear-gradient(115deg, #142B45 0%, #1D4966 65%, #0F766E 130%);
        border-radius:20px; padding:30px 34px; color:white;
        box-shadow:0 12px 30px rgba(20,43,69,.12);
        margin: 4px 0 22px 0;
    }
    .hero-kicker {
        color:#B9DCD8; text-transform:uppercase; letter-spacing:.14em;
        font-size:11px; font-weight:700; margin-bottom:10px;
    }
    .hero-title {
        color:white !important; font:800 30px 'Manrope',sans-serif;
        line-height:1.18; margin:0 0 9px 0;
    }
    .hero-copy { color:#E1EDF4; font-size:14px; max-width:720px; line-height:1.6; }
    .hero-pill {
        display:inline-block; margin-top:17px; padding:6px 11px;
        border:1px solid rgba(255,255,255,.24); border-radius:30px;
        color:#E8F5F3; font-size:11px; font-weight:600;
        background:rgba(255,255,255,.08);
    }
    .section-label {
        color:var(--teal); font-size:11px; font-weight:700;
        letter-spacing:.12em; text-transform:uppercase; margin-bottom:5px;
    }
    .section-heading {
        color:var(--navy); font:700 20px 'Manrope',sans-serif;
        margin:0 0 5px 0;
    }
    .section-help { color:var(--muted); font-size:13px; margin-bottom:14px; }
    .panel {
        background:white; border:1px solid var(--line); border-radius:16px;
        padding:20px 22px; box-shadow:0 4px 14px rgba(20,43,69,.035);
        margin-bottom:16px;
    }
    .metric {
        background:white; border:1px solid var(--line); border-radius:14px;
        padding:14px 16px; min-height:82px;
    }
    .metric-value { color:var(--navy); font:800 22px 'Manrope',sans-serif; }
    .metric-label { color:var(--muted); font-size:11px; margin-top:2px; }
    .answer-card {
        background:white; border:1px solid #DCE8E7; border-left:4px solid var(--teal);
        border-radius:14px; padding:21px 23px; margin:10px 0 14px 0;
        box-shadow:0 5px 16px rgba(20,43,69,.04);
    }
    .answer-text { color:#26384B; font-size:15px; line-height:1.75; }
    .answer-eyebrow {
        color:var(--teal); font-size:10px; font-weight:700;
        text-transform:uppercase; letter-spacing:.12em; margin-bottom:8px;
    }
    .meta-chip {
        display:inline-block; background:#EEF3F8; color:#3D5872;
        border-radius:20px; padding:5px 9px; margin:4px 5px 0 0;
        font-size:11px; font-weight:600;
    }
    .source-link { color:var(--teal) !important; font-weight:600; text-decoration:none; }
    .notice {
        border-radius:12px; padding:13px 15px; font-size:13px; line-height:1.55;
        background:#FFF8E8; border:1px solid #F1E2B9; color:#76551B;
    }
    .success-note {
        background:var(--teal-light); border:1px solid #CDE7E1;
        color:#155E58; border-radius:12px; padding:12px 14px; font-size:13px;
    }
    div.stButton > button[kind="primary"] {
        background:var(--teal); border:1px solid var(--teal);
        border-radius:10px; font-weight:700; min-height:44px;
    }
    div.stButton > button[kind="primary"]:hover {
        background:#0B625C; border-color:#0B625C;
    }
    div[data-testid="stTextArea"] textarea, div[data-testid="stSelectbox"] > div {
        border-radius:10px;
    }
    .footer {
        border-top:1px solid var(--line); margin-top:34px; padding:17px 0 5px 0;
        color:#8390A0; font-size:11px; text-align:center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# FILES AND MODEL
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "Multi_University_Helpdesk_Final_Dataset.csv"
DOCS_PATH = BASE_DIR / "rag_documents.json"
METADATA_PATH = BASE_DIR / "rag_metadata.json"
INDEX_PATH = BASE_DIR / "university_helpdesk_faiss.index"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

UNIVERSITIES = {
    "UAJK": "University of Azad Jammu and Kashmir",
    "NUST": "National University of Sciences and Technology",
}


@st.cache_resource(show_spinner="Loading the language embedding model...")
def load_model():
    return SentenceTransformer(MODEL_NAME)


@st.cache_resource(show_spinner="Loading the university knowledge base...")
def load_knowledge_base():
    required = [CSV_PATH, DOCS_PATH, METADATA_PATH, INDEX_PATH]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing project file(s): " + ", ".join(missing)
            + ". Keep app.py and all four data files in the same folder."
        )

    df = pd.read_csv(CSV_PATH).fillna("")
    with open(DOCS_PATH, "r", encoding="utf-8") as f:
        documents = json.load(f)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    index = faiss.read_index(str(INDEX_PATH))

    if not isinstance(metadata, list) or len(metadata) != len(df):
        raise ValueError("The metadata count does not match the CSV record count.")
    if len(documents) != len(df) or index.ntotal != len(df):
        raise ValueError("The JSON, CSV and FAISS record counts do not match.")
    if index.d != 384:
        raise ValueError(f"Expected 384-dimensional FAISS vectors, found {index.d}.")

    return df, documents, metadata, index


# ============================================================
# NOTEBOOK LOGIC: RECORD CLASSIFICATION
# ============================================================
def classify_record(record):
    question = str(record["question"]).lower()
    answer = str(record["answer"]).lower()
    text = question + " " + answer

    if any(word in text for word in [
        "merit calculation", "merit criteria", "75%", "10%", "15%"
    ]):
        return "Merit Calculation"

    if any(word in text for word in [
        "act/sat", "admission tests", "net or", "net score", "test options"
    ]):
        return "Admission Tests"

    if any(word in text for word in [
        "apply", "application portal", "register", "registration",
        "processing fee"
    ]):
        return "Application Procedure"

    if any(word in text for word in [
        "eligibility", "minimum percentage",
        "qualification requirements", "60%"
    ]):
        return "Eligibility Requirements"

    return "Additional Information"


# ============================================================
# NOTEBOOK LOGIC: RETRIEVAL
# ============================================================
def retrieve_multiple_documents(
    query, university, category, df, metadata, index, model, top_k=5
):
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    scores, indices = index.search(query_embedding, index.ntotal)
    retrieved_records = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        item = metadata[int(idx)]
        if university and item["university"] != university:
            continue
        if category and item["category"].lower() != category.lower():
            continue

        retrieved_records.append({
            "score": float(score),
            "question_id": item["question_id"],
            "university": item["university"],
            "category": item["category"],
            "question": str(df.iloc[int(idx)]["question"]),
            "answer": str(df.iloc[int(idx)]["answer"]),
            "source_url": item.get("source_url", ""),
            "campus": item.get("campus", ""),
            "academic_year": item.get("academic_year", ""),
            "verification_status": item.get("verification_status", ""),
        })

        if len(retrieved_records) >= top_k:
            break

    return retrieved_records


# ============================================================
# NOTEBOOK LOGIC: QUESTION SUPPORT CHECK
# ============================================================
def check_question_support(query, retrieved_records):
    query_lower = query.lower()
    personal_information_keywords = [
        "exact hostel room number",
        "room number assigned",
        "assigned to a particular student",
        "my assigned room",
        "my hostel room number",
    ]

    if any(keyword in query_lower for keyword in personal_information_keywords):
        return False, (
            "The available university dataset does not contain individual "
            "student hostel room assignments. For room allocation information, "
            "please contact the relevant hostel warden or the Directorate of "
            "Students' Affairs."
        )

    if not retrieved_records:
        return False, (
            "No supporting records were retrieved from the selected university "
            "and category. Try a different wording or choose “All categories”."
        )

    return True, ""


# ============================================================
# NOTEBOOK LOGIC: FINAL RELEVANCE FILTER (LATEST NOTEBOOK CELL)
# ============================================================
def filter_relevant_records(
    query, retrieved_records, similarity_threshold=0.60, overlap_threshold=0.70
):
    query_lower = query.lower()
    relevant_records = []
    target_sections = None
    preferred_question_id = None

    is_admissions = any(
        str(record.get("category", "")).strip().lower() == "admissions"
        for record in retrieved_records
    )

    if is_admissions:
        if any(term in query_lower for term in [
            "register for", "how do i register", "how can i register",
            "registration for", "entry test registration",
            "register for the nust entry test"
        ]):
            target_sections = ["Application Procedure"]
        elif any(term in query_lower for term in [
            "merit", "weightage", "aggregate calculation"
        ]):
            target_sections = ["Merit Calculation"]
        elif any(term in query_lower for term in [
            "eligibility", "eligible", "minimum percentage",
            "minimum marks", "qualification requirements"
        ]):
            target_sections = ["Eligibility Requirements"]
        elif any(term in query_lower for term in [
            "selection status", "merit list", "admission status", "check my result"
        ]):
            target_sections = ["Selection Status"]
        elif any(term in query_lower for term in [
            "which documents", "what documents", "documents do i need",
            "required documents"
        ]):
            target_sections = ["Required Documents"]
        elif "fee" in query_lower and any(term in query_lower for term in [
            "entry test", "net", "test fee"
        ]):
            target_sections = ["Entry Test Fee"]
        elif any(term in query_lower for term in [
            "application fee", "admission fee", "application charges"
        ]):
            target_sections = ["Application Fee"]
        elif any(term in query_lower for term in [
            "which admission tests", "available admission tests", "which tests",
            "act or sat", "act/sat", "accept act", "accept sat", "test options"
        ]):
            target_sections = ["Admission Tests"]
        elif any(term in query_lower for term in [
            "undergraduate admission", "undergraduate admission procedure",
            "admission procedure", "application procedure",
            "apply for admission", "how can i apply", "how do i apply",
            "how to apply", "admission at nust", "admission to nust"
        ]):
            target_sections = ["Application Procedure", "Admission Tests"]

    is_scholarship_types_question = (
        not is_admissions
        and any(term in query_lower for term in [
            "types of financial assistance", "what financial assistance",
            "available financial assistance", "financial aid options",
            "types of scholarships", "what scholarships", "available scholarships",
            "scholarships does nust offer", "forms of financial assistance"
        ])
    )

    has_uajk_scholarship_record = any(
        record.get("question_id") == "UAJK_SCH_002" for record in retrieved_records
    )
    is_uajk_scholarship_options_question = (
        not is_admissions and has_uajk_scholarship_record
        and any(term in query_lower for term in [
            "which scholarships", "what scholarships", "available scholarships",
            "scholarships can", "scholarships are available",
            "what financial assistance", "available financial assistance"
        ])
        and not any(term in query_lower for term in [
            "eligibility", "eligible", "who can qualify", "requirements to qualify"
        ])
    )

    has_uajk_credit_record = any(
        record.get("question_id") == "UAJK_DEG_002" for record in retrieved_records
    )
    is_uajk_undergraduate_credit_question = (
        not is_admissions and has_uajk_credit_record
        and "undergraduate" in query_lower
        and any(term in query_lower for term in [
            "credit", "credits", "credit hour", "credit hours"
        ])
        and not any(term in query_lower for term in [
            "associate degree", "associate"
        ])
    )

    has_nust_attendance_record = any(
        record.get("question_id") == "NUST_ATT_001" for record in retrieved_records
    )
    is_nust_attendance_requirement_question = (
        not is_admissions and has_nust_attendance_record
        and any(term in query_lower for term in ["attendance", "attend", "classes", "class"])
        and any(term in query_lower for term in [
            "final exam", "final exams", "end semester", "sit for", "appear in",
            "minimum", "required", "requirement", "how many", "percentage",
            "eligible", "eligibility"
        ])
        and not any(term in query_lower for term in [
            "calculate attendance", "calculation of attendance",
            "how is attendance calculated", "attendance marked"
        ])
    )

    is_uajk_attendance_contact_question = (
        not is_admissions
        and any(term in query_lower for term in [
            "contact", "who should i contact", "who can i contact",
            "attendance-related questions", "attendance related questions",
            "attendance contact", "attendance email", "attendance phone",
            "attendance office", "attendance department"
        ])
        and any(record.get("question_id") == "UAJK_ATT_004"
                for record in retrieved_records)
    )

    if is_uajk_scholarship_options_question:
        preferred_question_id = "UAJK_SCH_002"
    elif is_uajk_undergraduate_credit_question:
        preferred_question_id = "UAJK_DEG_002"
    elif is_nust_attendance_requirement_question:
        preferred_question_id = "NUST_ATT_001"
    elif is_uajk_attendance_contact_question:
        preferred_question_id = "UAJK_ATT_004"
    elif is_scholarship_types_question:
        preferred_question_id = "NUST_SCH_001"

    for record in retrieved_records:
        score = float(record.get("score", 0))
        if score < similarity_threshold:
            continue

        category_name = str(record.get("category", "")).strip()
        if is_admissions:
            section = classify_record(record)
            if target_sections is not None and section not in target_sections:
                continue
        else:
            section = category_name if category_name else "Additional Information"

        record["section"] = section
        relevant_records.append(record)

    relevant_records.sort(
        key=lambda record: float(record.get("score", 0)), reverse=True
    )

    if preferred_question_id and relevant_records:
        preferred_records = [
            record for record in relevant_records
            if record.get("question_id") == preferred_question_id
        ]
        if preferred_records:
            relevant_records = preferred_records[:1]
        elif not is_admissions:
            relevant_records = relevant_records[:1]
    elif not is_admissions and relevant_records:
        relevant_records = relevant_records[:1]

    return relevant_records


# ============================================================
# COMPLETE NOTEBOOK PIPELINE: STRICT THRESHOLD + FALLBACK
# ============================================================
def run_rag_pipeline(query, university, category, df, metadata, index, model):
    retrieved = retrieve_multiple_documents(
        query=query,
        university=university,
        category=category,
        df=df,
        metadata=metadata,
        index=index,
        model=model,
        top_k=5,
    )

    supported, support_message = check_question_support(query, retrieved)
    if not supported:
        return {"status": "unsupported", "message": support_message,
                "retrieved": retrieved, "selected": []}

    selected = filter_relevant_records(
        query, retrieved, similarity_threshold=0.60, overlap_threshold=0.70
    )
    used_fallback = False

    if not selected:
        selected = filter_relevant_records(
            query, retrieved, similarity_threshold=0.55, overlap_threshold=0.70
        )
        used_fallback = True

    if not selected:
        return {
            "status": "not_found",
            "message": (
                "The retrieved records did not pass the relevance checks. "
                "The system has not generated an answer because the available "
                "evidence is insufficient for this question."
            ),
            "retrieved": retrieved,
            "selected": [],
            "used_fallback": used_fallback,
        }

    return {
        "status": "success",
        "message": "",
        "retrieved": retrieved,
        "selected": selected,
        "used_fallback": used_fallback,
    }


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand-row">
            <div class="brand-mark">🎓</div>
            <div>
                <div class="brand-name">University Helpdesk</div>
                <div class="brand-sub">Verified student information</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### Search settings")
    university_label = st.selectbox(
        "Choose your university",
        list(UNIVERSITIES.keys()),
        format_func=lambda key: f"{key} · {UNIVERSITIES[key]}",
    )
    selected_university = UNIVERSITIES[university_label]

    try:
        df_for_options, _, _, _ = load_knowledge_base()
        category_options = ["All categories"] + sorted(
            df_for_options.loc[
                df_for_options["university"] == selected_university, "category"
            ].dropna().astype(str).unique().tolist()
        )
    except Exception:
        category_options = ["All categories"]

    category_label = st.selectbox("Choose a topic", category_options)
    selected_category = None if category_label == "All categories" else category_label

    st.markdown("---")
    st.markdown("### About this service")
    st.caption(
        "A retrieval-based university information assistant for UAJK and NUST. "
        "Answers are selected from the project's verified source records."
    )
    st.caption("Coverage: 137 records · English · 2 universities")
    st.markdown("---")
    st.caption("For official decisions, confirm current rules with the university.")


# ============================================================
# MAIN PAGE
# ============================================================
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">Student information • UAJK & NUST</div>
        <div class="hero-title">Clear answers for your<br>university journey.</div>
        <div class="hero-copy">
            Ask about admissions, fees, examinations, scholarships, attendance,
            academic calendars, degree requirements and hostel information.
            Answers are grounded in the records available in this helpdesk.
        </div>
        <div class="hero-pill">✦ Source-grounded university assistance</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Compact project overview metrics.
m1, m2, m3 = st.columns(3)
with m1:
    st.markdown(
        '<div class="metric"><div class="metric-value">137</div>'
        '<div class="metric-label">University knowledge records</div></div>',
        unsafe_allow_html=True,
    )
with m2:
    st.markdown(
        '<div class="metric"><div class="metric-value">02</div>'
        '<div class="metric-label">Universities covered</div></div>',
        unsafe_allow_html=True,
    )
with m3:
    st.markdown(
        '<div class="metric"><div class="metric-value">08</div>'
        '<div class="metric-label">Information categories</div></div>',
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="section-label">Ask the helpdesk</div>', unsafe_allow_html=True)
st.markdown('<div class="section-heading">What would you like to know?</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="section-help">Searching <b>{selected_university}</b>'
    + (f' · {selected_category}' if selected_category else ' · all topics')
    + '</div>',
    unsafe_allow_html=True,
)

with st.form("helpdesk_question_form", clear_on_submit=False):
    question = st.text_area(
        "Your question",
        placeholder="For example: How can I apply for admission to UAJK?",
        height=105,
        label_visibility="collapsed",
    )
    submitted = st.form_submit_button(
        "Search university records  →", type="primary", use_container_width=True
    )

if submitted:
    if not question.strip():
        st.warning("Please enter a question before searching.")
    else:
        try:
            df, documents, metadata, index = load_knowledge_base()
            model = load_model()

            with st.spinner("Searching verified university records..."):
                result = run_rag_pipeline(
                    query=question.strip(),
                    university=selected_university,
                    category=selected_category,
                    df=df,
                    metadata=metadata,
                    index=index,
                    model=model,
                )

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-label">Helpdesk response</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-heading">Search results</div>', unsafe_allow_html=True)

            if result["status"] == "success":
                st.markdown(
                    '<div class="success-note">✓ Supporting information found in the selected university records.</div>',
                    unsafe_allow_html=True,
                )
                if result.get("used_fallback"):
                    st.caption(
                        "The primary relevance threshold did not select a record; "
                        "the notebook's controlled fallback threshold was applied."
                    )

                for record in result["selected"]:
                    st.markdown(
                        f"""
                        <div class="answer-card">
                            <div class="answer-eyebrow">{record.get('section', record['category'])}</div>
                            <div class="answer-text">{record['answer']}</div>
                            <div style="margin-top:13px;">
                                <span class="meta-chip">{record['university']}</span>
                                <span class="meta-chip">{record['category']}</span>
                                <span class="meta-chip">Record {record['question_id']}</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    source_url = str(record.get("source_url", "")).strip()
                    if source_url.startswith(("https://", "http://")):
                        st.markdown(
                            f'**Official source:** [{source_url}]({source_url})'
                        )
                    else:
                        st.caption("No source URL is available for this record.")

                    with st.expander("View record details"):
                        st.write("**Original dataset question:**", record["question"])
                        st.write("**Similarity score:**", f"{record['score']:.4f}")
                        st.write("**Campus:**", record.get("campus") or "Not specified")
                        st.write(
                            "**Academic year:**",
                            record.get("academic_year") or "Not specified",
                        )
                        st.write(
                            "**Verification status:**",
                            record.get("verification_status") or "Not specified",
                        )

                st.caption(
                    "Similarity is a retrieval score, not a probability that the answer is correct. "
                    "Check the linked official source for current requirements and deadlines."
                )

            else:
                st.markdown(
                    f'<div class="notice"><b>Answer not provided</b><br>{result["message"]}'
                    '</div>',
                    unsafe_allow_html=True,
                )
                if result.get("retrieved"):
                    with st.expander("See why the records were not selected"):
                        for rec in result["retrieved"]:
                            st.write(
                                f"**{rec['question_id']}** · {rec['category']} · "
                                f"similarity {rec['score']:.4f}"
                            )
                            st.write(rec["question"])

        except Exception as exc:
            st.error("The helpdesk could not start. Please check the project files.")
            st.exception(exc)

else:
    st.markdown(
        """
        <div class="panel">
            <div class="section-label">How it works</div>
            <div style="font:700 16px 'Manrope';color:#142B45;margin-bottom:7px;">
                Search → Review → Verify
            </div>
            <div style="color:#68788A;font-size:13px;line-height:1.7;">
                Select a university and topic, enter your question, and the system
                searches its indexed university records. If it cannot find sufficiently
                relevant supporting information, it will tell you rather than invent an answer.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="footer">
        Multi-University Helpdesk · UAJK & NUST · Built with Streamlit and retrieval-based RAG
        <br>Information is limited to the records in this prototype. Always confirm time-sensitive
        policies with the relevant university.
    </div>
    """,
    unsafe_allow_html=True,
)
