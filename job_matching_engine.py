import streamlit as st
import pandas as pd
import pdfplumber
import re
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Resume Job Matcher",
    page_icon="💼",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
body {
    background-color: #f0f4f8;
}
.job-card { 
    background: white;
    padding: 1.5rem; 
    border-radius: 12px; 
    border-left: 5px solid #3b82f6;
    margin-bottom: 1rem;
    box-shadow: 0 4px 8px rgba(0,0,0,0.1);
}
.score-header {
    font-size: 1.1rem;
    font-weight: 600;
    color: #1e293b;
}
</style>
""", unsafe_allow_html=True)

st.title("AI Resume Job Matcher")
st.markdown("Upload your resume and get intelligent job recommendations with clear explanations.")
st.markdown("---")

# ---------------- JOB DATA ----------------
jobs = pd.DataFrame([
    {"title": "Data Scientist", "skills": "Python Machine Learning SQL Deep Learning Statistics Pandas NumPy", "location": "Mumbai", "salary": 1500000, "experience": 2},
    {"title": "ML Engineer", "skills": "Python Machine Learning Deep Learning NLP TensorFlow PyTorch", "location": "Bangalore", "salary": 1800000, "experience": 3},
    {"title": "Frontend Developer", "skills": "React HTML CSS JavaScript UI UX Redux", "location": "Hyderabad", "salary": 900000, "experience": 1},
    {"title": "Data Analyst", "skills": "Python SQL Excel Power BI Data Analysis Visualization", "location": "Pune", "salary": 800000, "experience": 1},
    {"title": "Cloud Engineer", "skills": "AWS Azure Docker Kubernetes DevOps Linux CI CD", "location": "Bangalore", "salary": 1400000, "experience": 2},
    {"title": "Cyber Security Analyst", "skills": "Cybersecurity Network Security Ethical Hacking Firewalls Python", "location": "Delhi", "salary": 1100000, "experience": 2}
])

# ---------------- INPUT SECTION ----------------
col1, col2, col3 = st.columns([3, 1, 1])

with col1:
    uploaded_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"], help="Supports standard PDF resumes")

with col2:
    preferred_location = st.selectbox("Preferred Location", ["Any", "Mumbai", "Bangalore", "Hyderabad", "Pune", "Delhi"])

with col3:
    candidate_experience = st.number_input("Years of Experience", min_value=0, max_value=50, value=1)

st.markdown("---")
expected_salary = st.number_input("Expected Salary (₹)", min_value=0, value=500000)

# ---------------- EXTRACT RESUME TEXT ----------------
@st.cache_data
def extract_resume_text(pdf_file):
    if not pdf_file:
        return ""
    resume_text = ""
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                resume_text += text
    # Clean text
    resume_text = resume_text.lower()
    resume_text = re.sub(r'[^a-zA-Z\s]', ' ', resume_text)
    resume_text = re.sub(r'\s+', ' ', resume_text).strip()
    return resume_text

resume_text = extract_resume_text(uploaded_file)

# ---------------- ANALYZE & MATCH ----------------
if st.button("Analyze & Find Matches"):

    if not resume_text:
        st.error("Please upload a valid resume first")
    else:
        with st.spinner("Analyzing your resume..."):
            time.sleep(1.5)
            
            # Skill Match
            jobs["job_skills"] = jobs["skills"].apply(lambda x: set(x.lower().split()))
            resume_skills = set(resume_text.split())
            jobs["skill_match"] = jobs["job_skills"].apply(lambda js: len(js & resume_skills)/len(js) if len(js)>0 else 0)

            # Experience Score (0-1)
            jobs["experience_score"] = jobs["experience"].apply(lambda x: 1 if candidate_experience >= x else candidate_experience/x)

            # Salary Score (0-1)
            jobs["salary_score"] = jobs["salary"].apply(lambda x: 1 if expected_salary <= x else expected_salary/x)

            # Location Score (0.1 if matches, else 0)
            if preferred_location != "Any":
                jobs["location_score"] = jobs["location"].apply(lambda x: 0.1 if x==preferred_location else 0)
            else:
                jobs["location_score"] = 0

            # Weighted final score
            jobs["final_score"] = (
                0.5 * jobs["skill_match"] +
                0.25 * jobs["experience_score"] +
                0.15 * jobs["salary_score"] +
                0.1 * jobs["location_score"]
            ) * 100

            # Filter only jobs with at least 20% match
            jobs_filtered = jobs[jobs["final_score"] >= 20].sort_values(by="final_score", ascending=False).reset_index(drop=True)
            top_jobs = jobs_filtered.head(5)

        # ---------------- DISPLAY ----------------
        st.subheader("Top Job Recommendations")

        for idx, (_, row) in enumerate(top_jobs.iterrows()):
            matched_skills = list(row["job_skills"] & resume_skills)
            missing_skills = list(row["job_skills"] - resume_skills)
            match_score = int(row["final_score"])

            st.markdown(f'<div class="job-card">', unsafe_allow_html=True)
            st.markdown(f"### {row['title']}")
            st.write(f"Location: {row['location']} | Salary: ₹{row['salary']:,} per year | Required Exp: {row['experience']} yrs")
            st.progress(match_score/100)

            if match_score >= 80:
                st.success(f"Match Score: {match_score}% • Excellent")
            elif match_score >= 50:
                st.info(f"Match Score: {match_score}% • Good")
            else:
                st.warning(f"Match Score: {match_score}% • Moderate")

            # Skills matched/missing
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Skills Matched**")
                st.write(", ".join(matched_skills) if matched_skills else "General profile match")
            with col2:
                st.markdown("**Skills to Improve**")
                st.write(", ".join(missing_skills) if missing_skills else "Perfect match!")

            st.markdown("</div>", unsafe_allow_html=True)

st.markdown("---")
st.caption("Powered by AI • Optimized for Indian Job Market")