
import os
from io import BytesIO

from flask import Flask, request, jsonify, render_template
from google import genai
import PyPDF2

app = Flask(__name__)

# Limit uploaded PDF size to 10 MB
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Get Gemini API key from environment variables
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Initialize Gemini client only when the API key is available
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


def extract_text_from_pdf(pdf_file):
    """Extract text from an uploaded PDF without saving it to disk."""
    text = ""

    try:
        pdf_data = BytesIO(pdf_file.read())
        reader = PyPDF2.PdfReader(pdf_data)

        for page in reader.pages:
            text += page.extract_text() or ""

    except Exception as e:
        print(f"Error extracting PDF: {e}")

    return text


def analyze_resume_vs_jd(resume_text, jd_text):
    """Analyze resume against the job description using Gemini."""

    if not client:
        return None, "Gemini API key is not configured."

    prompt = f"""
    You are an expert ATS (Applicant Tracking System) and Career Coach.

    Job Description:
    {jd_text}

    Resume:
    {resume_text}

    Please perform a detailed analysis and provide:

    1. Match Score (0-100):
       A numerical score indicating how well the candidate fits the role.

    2. Analysis Summary:
       A brief overview of the candidate's fit.

    3. Key Strengths:
       What makes this candidate a good fit?

    4. Improvements Needed:
       Specific areas where the resume or candidate profile can be enhanced.

    5. Missing Critical Skills:
       Skills mentioned in the job description but missing from the resume.

    6. Quality Discussion:
       Discuss whether the candidate's professional qualities match the company's needs.

    Format your response clearly with headings and bullet points.
    """

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        if not response.text:
            return None, "Gemini returned an empty response. Please try again."

        return response.text, None

    except Exception as e:
        print(f"Gemini API error: {e}")
        return None, "Error during AI analysis. Please try again later."


@app.route("/analyze", methods=["POST"])
def analyze():

    # Check whether a resume was uploaded
    if "resume" not in request.files:
        return jsonify({"error": "Resume PDF required"}), 400

    resume_file = request.files["resume"]

    # Get job description
    jd_text = request.form.get("job_description", "").strip()

    if not jd_text:
        return jsonify({"error": "Job description required"}), 400

    # Check whether a file was selected
    if not resume_file or not resume_file.filename:
        return jsonify({"error": "No file selected"}), 400

    # Accept only PDF files
    if not resume_file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Please upload a PDF file"}), 400

    # Extract resume text directly from memory
    resume_text = extract_text_from_pdf(resume_file)

    if not resume_text.strip():
        return jsonify({
            "error": "Could not extract text from the PDF. Please upload a text-based PDF."
        }), 400

    # Perform ATS analysis
    analysis_result, error = analyze_resume_vs_jd(
        resume_text,
        jd_text
    )

    if error:
        return jsonify({"error": error}), 500

    return jsonify({
        "analysis": analysis_result
    }), 200


# Handle oversized uploads
@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "File is too large. Maximum upload size is 10 MB."
    }), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
