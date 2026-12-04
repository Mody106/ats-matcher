# 🎯 Smart ATS Resume Matcher

An AI-powered **Applicant Tracking System (ATS) Resume Matcher** built with **Python**, **Streamlit**, and **Scikit-Learn** to compare resumes (PDF) against job descriptions, calculate similarity scores, and identify missing or matched keywords.

## ✨ Features
- **PDF Resume Extraction:** Extracts text directly from uploaded PDF resumes using `PyPDF2`.
- **ATS Match Score:** Uses **TF-IDF Vectorization** and **Cosine Similarity** to compute a match percentage between the CV and Job Description.
- **Keyword Gap Analysis:** Highlights key terms from the job description present in the resume versus keywords that are missing.
- **Interactive UI & Chart:** Includes custom styling, progress bars, summary metrics, and an interactive **Altair** bar chart.

## 🛠️ Tech Stack
- **Language:** Python
- **Web Framework:** Streamlit
- **NLP & ML:** Scikit-Learn (`TfidfVectorizer`, `cosine_similarity`)
- **PDF Processing:** PyPDF2
- **Data & Visualization:** Pandas, Altair

## 🚀 Run Locally
1. Clone the repository:
   git clone(https://github.com/Mody106/ats-matcher.git)
   cd ats-matcher
   pip install -r requirements.txt
   streamlit run app.py

# 👨‍💻 Author

Developed by **Mohamed Tawfik** — [LinkedIn](https://www.linkedin.com/in/mohamed-tawfik6)
