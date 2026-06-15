# MIA – Media Innovation Assistant

MIA is an AI-powered web application built for **Media Campus** to help media professionals and students submit, evaluate, and explore media innovation ideas. It uses a Retrieval-Augmented Generation (RAG) pipeline to evaluate ideas against real MIA validation criteria and provide structured, instant feedback.

---

## Features

- **MIA Chatbot** – Ask questions about privacy, submission criteria, or how the platform works. Powered by a Groq LLM with context from MIA's knowledge base using RAG.
- **Idea Submission** – Submit a media innovation idea and get instant AI evaluation including strengths, weaknesses, a score out of 10, and a justification. Includes a real-time idea quality indicator before evaluation.
- **Explore Ideas** – Browse real-world project examples scraped from the XR Lab website, with collaboration status, project details, and dataset statistics.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| LLM | Groq API (LLaMA 3.3 70B) |
| RAG Pipeline | LangChain + FAISS + HuggingFace Embeddings |
| Data Collection | BeautifulSoup, Requests |
| Data Processing | Pandas, NumPy |
| Testing | Pytest |
| Language | Python 3.10+ |

---

## Project Structure

```
├── app.py                          # Main Streamlit UI
├── llm.py                          # MIAEvaluator class — LLM and RAG logic
├── analysis.py                     # Idea quality scoring and dataset statistics
├── data.py                         # Project data loading
├── ideas_data.py                   # Static ideas data
├── xr_lab_projects.csv             # Scraped XR Lab project data
├── xr_lab_projects_with_status.csv # Processed project data with status fields
├── scrape_xr.ipynb                 # Web scraping notebook (XR Lab)
├── logo.png                        # MIA logo
├── Tests/
│   └── test_analysis.py            # Unit tests for analysis module
├── requirements.txt                # Python dependencies
└── README.md
```

---

## Architecture

### Modular Design
The project is split into focused modules: `llm.py` handles all LLM and RAG logic through the `MIAEvaluator` class, `analysis.py` contains the idea quality scoring algorithm and dataset statistics, `data.py` handles data loading, and `app.py` contains only the UI layer.

### RAG Pipeline
The `MIAEvaluator` class loads `mia_knowledge.txt`, splits it into chunks, and indexes it using FAISS with HuggingFace sentence embeddings (`all-MiniLM-L6-v2`). When a user submits an idea or asks a question, the most relevant chunks are retrieved and passed to the LLM for a grounded response.

### Idea Quality Algorithm
Before evaluation, each submitted idea is analyzed using a heuristic scoring algorithm in `analysis.py` that checks word count, sentence structure, relevance keywords, and specificity indicators. The result is shown to the user as a live quality indicator (Weak / Moderate / Strong).

### Data Collection
Project examples in the Explore Ideas section were collected using a custom web scraper (`scrape_xr.ipynb`) that extracts project titles, descriptions, and images from the XR Lab website using `requests` and `BeautifulSoup`. Summary statistics are computed using NumPy.

---

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/Parisa7422/MIA.git
cd MIA
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set up your API key
Create a `.env` file in the root folder:
```
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Run the app
```bash
python -m streamlit run app.py
```

### 5. Run the tests
```bash
python -m pytest Tests/test_analysis.py -v
```

---

## MIA Validation Criteria

Due to confidentiality agreements with Media Campus Nederland, the full validation criteria cannot be shared publicly. The evaluation logic is powered by a private knowledge base (`mia_knowledge.txt`) that is loaded at runtime and used as context in the RAG pipeline. The LLM evaluates each submitted idea against these criteria and returns structured feedback including strengths, weaknesses, a score out of 10, and a justification.

---

## Author

**Parisa Mohammadtahery**  
Frontend & Full-Stack Developer  
[GitHub](https://github.com/Parisa7422) | [LinkedIn](https://www.linkedin.com/in/parisa-taheryy/)
