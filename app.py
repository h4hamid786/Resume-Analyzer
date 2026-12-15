from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2
import re
import pickle
import os

app = Flask(__name__)

# Load model and vectorizer
MODEL_PATH = "job_model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"

try:
    model = pickle.load(open(MODEL_PATH, "rb"))
    vectorizer = pickle.load(open(VECTORIZER_PATH, "rb"))
except Exception as e:
    print("Error loading model:", e)
    model = None
    vectorizer = None


@app.route("/")
def home():
    return render_template("index.html")

import re

def clean_text(text):
    if not isinstance(text, str):
        return ""

    # Remove weird encoding chars
    text = text.encode('utf-8', 'ignore').decode('utf-8')

    # Replace bad symbols like Â€ï¿½ with dash
    text = text.replace("Â€ï¿½", "-")
    text = text.replace("–", "-")
    text = text.replace("—", "-")

    # Remove non-ascii junk
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)

    return text.strip()

# Job Prediction
def predict_job(skills):
    if not skills or skills.strip() == "":
        return {"predicted": "No skills detected", "top3": []}

    skills = skills.lower()
    vec = vectorizer.transform([skills])

    pred = model.predict(vec)[0]

    probs = model.predict_proba(vec)
    top3 = probs.argsort()[0][-3:][::-1]

    results = {
        "predicted": pred,
        "top3": [model.classes_[i] for i in top3]
    }

    return results


# Skill Extraction
def extract_skills_from_resume(text):

    skill_headings = [
        "TECHNICAL SKILLS",
        "SKILLS",
        "CORE SKILLS",
        "TECHNICAL EXPERTISE",
        "TECH STACK",
        "TOOLS & TECHNOLOGIES"
    ]

    lines = text.split("\n")
    skills_section = []
    capture = False

    for line in lines:
        clean_line = line.strip()

        if any(h.lower() in clean_line.lower() for h in skill_headings):
            capture = True
            continue

        if capture:
            if (
                len(clean_line) < 40 and
                clean_line.isalpha() and
                clean_line.lower() not in [h.lower() for h in skill_headings]
            ):
                break

            skills_section.append(clean_line)

    skills_text = " ".join(skills_section)

    # Cleaning
    skills_text = re.sub(r"(?m)^[\s]*[-•●▪✔➤➢*]+\s*", "", skills_text)
    skills_text = re.sub(r"[A-Za-z/ ]+:\s*", "", skills_text)

    skills = re.split(r",|\n", skills_text)
    skills = [re.sub(r"[^A-Za-z0-9.+# ]", "", s) for s in skills]
    skills = [s.strip() for s in skills if s.strip()]

    skills = list(dict.fromkeys(skills))

    return ", ".join(skills)

# Similarity Calculation
def calculate_similarity(resume_text, job_description):
    temp_vectorizer = TfidfVectorizer()   # renamed to avoid conflict
    tfidf_matrix = temp_vectorizer.fit_transform([job_description, resume_text])

    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
    similarity = round(similarity.item() * 100, 2)

    return similarity

# PDF Text Extraction
def extract_text_from_pdf(file):
    try:
        pdf_reader = PyPDF2.PdfReader(file)
        text = ""

        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text

        return text

    except Exception as e:
        print("Error reading PDF:", e)
        return ""


# Main Route
@app.route('/similarity', methods=['POST'])
def get_similarity_score():
    job_description = request.form.get('job_description')
    resume = request.files.get('resume')

    if not job_description or not resume:
        return render_template('index.html', message="All fields are mandatory")

    # Extract resume text
    resume_text = extract_text_from_pdf(resume)

    if not resume_text:
        return render_template('index.html', message="Could not read PDF file")

    # -------- SIMILARITY SCORE --------
    similarity_score = calculate_similarity(resume_text, job_description)

    # -------- SKILL EXTRACTION + PREDICTION --------
    skills = extract_skills_from_resume(resume_text)
    print("Extracted Skills:", skills)  # debug

    result = predict_job(skills)

    # Clean properly (field-wise)
    predicted = clean_text(result["predicted"])
    top3 = [clean_text(job) for job in result["top3"]]

    return render_template(
        'index.html',
        message=f"Similarity Score: {similarity_score}%",
        prediction=predicted,
        top3=top3
    )


if __name__ == "__main__":
    app.run(debug=True)