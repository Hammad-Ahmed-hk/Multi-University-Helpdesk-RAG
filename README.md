# 🎓 Multi-University Helpdesk RAG System

### An AI-powered university information assistant for UAJK and NUST

A source-grounded question-answering application that helps students find relevant university information without searching through multiple documents and webpages.

The **Multi-University Helpdesk** uses semantic search and vector similarity to retrieve relevant university records and display answers with their original source links.

## 🌐 Live Demo

**Try the application here:**

👉 https://multi-university-appdesk-rag-fips6cgawulnczjhvnlcou.streamlit.app/

**GitHub Repository:**  
https://github.com/Hammad-Ahmed-hk/Multi-University-Helpdesk-RAG

## 🏛️ Universities Covered

- **University of Azad Jammu and Kashmir (UAJK)**
- **National University of Sciences and Technology (NUST)**

The current dataset contains **137 university knowledge records** covering both universities.

## ✨ Key Features

- **Semantic Search:** Finds relevant university information based on the meaning of a student's question.
- **University Selection:** Search specifically within UAJK or NUST records.
- **Category Filtering:** Narrow searches by information category.
- **Source-Grounded Answers:** Displays retrieved answers with their original source links.
- **Relevance Filtering:** Avoids presenting answers when supporting information is insufficient.
- **Student-Focused Interface:** A clean, responsive Streamlit interface designed for university information searches.

### 📚 Information Categories

The system currently covers eight categories:

1. Admissions
2. Fees
3. Examinations
4. Academic Calendar
5. Scholarships
6. Attendance Rules
7. Degree Requirements
8. Hostel Information

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Pandas | Dataset processing and management |
| Streamlit | Interactive web application |
| Sentence Transformers | Semantic text embeddings |
| all-MiniLM-L6-v2 | 384-dimensional embedding model |
| FAISS | Efficient vector similarity search |
| JSON | Document and metadata storage |

## 🧠 How It Works

The application follows a retrieval-based question-answering workflow.

1. **Question Input:** A student enters a university-related question.
2. **Embedding Generation:** The question is converted into a semantic vector using Sentence Transformers.
3. **Vector Search:** FAISS searches the indexed university records for similar content.
4. **Relevance Checking:** Retrieved records are checked against relevance/support criteria.
5. **Answer Display:** The application presents the relevant stored answer and its source link.
6. **Unsupported Queries:** If sufficiently relevant information is unavailable, the system returns an unsupported response instead of inventing an answer.

### System Workflow

`Student Question → Text Embedding → FAISS Search → Relevance Filtering → Answer + Source`

**Technical clarification:** This prototype uses pre-stored question-and-answer records, semantic embeddings, and retrieval-based response selection. It does not currently generate answers using an LLM.

## 📂 Project Structure

```text
Multi-University-Helpdesk-RAG/
│
├── app.py
├── Multi_University_Helpdesk_Final_Dataset.csv
├── rag_documents.json
├── rag_metadata.json
├── university_helpdesk_faiss.index
├── multi-university-helpdesk-v3-fixed.ipynb
├── requirements.txt
├── .gitignore
│
└── README.md
```

Keep the dataset, document, metadata, and FAISS index files in the same directory as `app.py`.

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Hammad-Ahmed-hk/Multi-University-Helpdesk-RAG.git
```

### 2. Open the Project Directory

```bash
cd Multi-University-Helpdesk-RAG
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

**Windows Command Prompt:**

```bat
venv\Scripts\activate
```

**PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

Open the local address provided by Streamlit, usually:

http://localhost:8501

**Note:** The first run may download the Sentence Transformer model. An internet connection is required if the model is not already cached locally.

### Optional: Configure the Model Cache

If your C: drive has limited space, you can store the model cache on another drive.

```bat
set HF_HOME=G:\HuggingFace_Cache
```

Run this before launching the application.

## 📊 Prototype Evaluation

The retrieval system was evaluated using small, manually prepared test sets.

| Evaluation Test | Result |
|---|---:|
| Predefined questions — Top-1 accuracy | 100% |
| Predefined questions — Hit@5 | 100% |
| Predefined questions — MRR | 1.0 |
| Rephrased questions — Raw retrieval Top-1 | 70% |
| Rephrased questions — Hit@5 | 100% |
| Rephrased questions — With relevance filtering | 10/10 correct |
| Final selection checks | 6/6 correct |

**Evaluation limitation:** These results come from small prepared test sets and should not be interpreted as general real-world accuracy. Evaluation on larger, unseen student questions is a planned improvement.

## 🚀 Current Project Status

- [x] University dataset preparation
- [x] Document and metadata processing
- [x] Sentence Transformer embedding generation
- [x] FAISS vector indexing
- [x] Semantic retrieval pipeline
- [x] Relevance and support filtering
- [x] Streamlit application development
- [x] GitHub repository setup
- [x] Streamlit Community Cloud deployment
- [ ] Broader testing with unseen student questions
- [ ] Additional verified university records

## 🔮 Future Improvements

- Expand the verified knowledge base for both universities.
- Introduce Urdu-language question support.
- Improve retrieval quality using larger evaluation datasets.
- Add automatic checks for outdated university information.
- Collect student feedback to improve the application.
- Explore additional university integrations.
- Improve the interface and user experience.

## ⚠️ Disclaimer

This is an independent academic and portfolio prototype. It is not an official service of UAJK or NUST and is not affiliated with either institution.

The application provides information based on the records currently available in its knowledge base. Students should always confirm time-sensitive information, including fees, admission deadlines, examination policies, and university rules, through official university sources.

## 👨‍💻 Project Purpose

This project demonstrates the practical application of semantic search, vector databases, information retrieval, and interactive web application development to address a real-world problem in higher education.

**Built with Python, Streamlit, Sentence Transformers, and FAISS.**
