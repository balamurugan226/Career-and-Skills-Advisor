import os
import logging
import re
import time
from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_migrate import Migrate
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime
from sqlalchemy import func as db_func
import google.generativeai as genai
from markupsafe import Markup
from dotenv import load_dotenv

# File upload imports
from werkzeug.utils import secure_filename
import PyPDF2 # NOTE: This library must be installed (pip install PyPDF2) for PDF parsing to work.

# -------------------- CONFIG --------------------
load_dotenv()
app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'supersecretkey')
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///ai_career_advisor.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
migrate = Migrate(app, db)

# Configure file upload
UPLOAD_FOLDER = os.path.join(os.getcwd(), 'uploads')
ALLOWED_EXTENSIONS = {'pdf'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

API_KEY = os.getenv("GEMINI_API_KEY", "your_api_key")
genai.configure(api_key=API_KEY)

# -------------------- DATABASE MODELS --------------------
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    interests = db.Column(db.Text)
    skills = db.Column(db.Text)
    academic_background = db.Column(db.Text)
    career_goals = db.Column(db.Text)
    language = db.Column(db.String(10), default="en")
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    recommendations = db.relationship('Recommendation', backref='user', lazy=True)
    resumes = db.relationship('Resume', backref='user', lazy=True)

class Recommendation(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    ai_response = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    rating = db.Column(db.Integer) # 1 to 5 rating

class Resume(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    resume_text = db.Column(db.Text, nullable=False)
    ai_feedback = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class Job(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text, nullable=False)
    posted_at = db.Column(db.DateTime, default=datetime.utcnow)

# -------------------- TEMPLATE FILTER --------------------
@app.template_filter('nl2br')
def nl2br(text):
    """Converts newlines to <br> tags for HTML rendering."""
    if text:
        return Markup(text.replace('\n', '<br>'))
    return ""

# -------------------- HELPER FUNCTIONS --------------------
def allowed_file(filename):
    """Checks if the file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def safe_generate_content(model, prompt, retries=3):
    """Handles API calls with basic retry logic."""
    for attempt in range(retries):
        try:
            return model.generate_content(prompt).text
        except Exception as e:
            logging.error(f"AI call attempt {attempt+1} failed: {e}")
            time.sleep(1)
    return "AI service error occurred. Please try again later."

def get_ai_career_advice(interests, skills, academic, goals, language="en"):
    """Generates structured career advice using Gemini."""
    lang_msg = "Provide the answer in English." if language == "en" else "Answer in Tamil language."
    prompt = f"""
You are an expert career advisor. Provide clear, actionable advice.

Student Profile:
- Interests: {interests}
- Skills: {skills}
- Academic Background: {academic}
- Career Goals: {goals or 'Not specified'}

Please provide the response in this format:
## 🎯 TOP 3 CAREER MATCHES
[List 3 specific career paths with brief explanations]

## 💪 SKILLS TO DEVELOP
[List key skills to focus on]

## 📚 RECOMMENDED LEARNING PATH
[Suggest courses, certifications, or learning resources]

## 🚀 NEXT 3 ACTION STEPS
[Specific actionable steps to take immediately]

{lang_msg}
"""
    model = genai.GenerativeModel("gemini-2.5-flash")
    return safe_generate_content(model, prompt)

def get_resume_feedback(resume_text):
    """Generates comprehensive resume feedback using Gemini."""
    prompt = f"""
You are an expert AI career coach and resume specialist. Analyze the following resume comprehensively and provide detailed, actionable feedback.

Resume to analyze:
{resume_text}

Provide a comprehensive analysis with the following structure:

OVERALL IMPRESSION:
- List specific strengths you observe
- Identify key areas that need improvement
- Give an overall assessment

SECTION-BY-SECTION FEEDBACK:
1. Professional Summary/Objective:
    - Current version analysis
    - Specific improvement suggestions
    - Provide a rewritten example

2. Skills Section:
    - Missing technical skills to add
    - Frameworks and tools to specify
    - Soft skills integration suggestions

3. Professional Experience:
    - Review each role's bullet points
    - Suggest STAR method improvements
    - Provide before/after examples

4. Education:
    - Assessment and suggestions for improvement

MISSING SKILLS AND AREAS TO HIGHLIGHT:
- Critical technical skills missing
- Industry-specific knowledge gaps
- Recommended certifications or projects
- Portfolio/GitHub suggestions

QUANTIFICATION OPPORTUNITIES:
- Identify areas where metrics can be added
- Suggest specific types of measurements
- Examples of how to quantify achievements

FINAL RECOMMENDATIONS:
- Top 3 priority improvements
- Timeline for implementation
- Additional resources or next steps
"""
    model = genai.GenerativeModel("gemini-2.5-flash")
    return safe_generate_content(model, prompt)

def parse_resume_feedback(feedback_text):
    """Parses structured AI resume feedback into a dictionary."""
    sections = {
        'overall_impression': '',
        'section_feedback': '',
        'missing_skills': '',
        'quantification': '',
        'final_recommendations': ''
    }
    parts = re.split(r'(OVERALL IMPRESSION:|SECTION-BY-SECTION FEEDBACK:|MISSING SKILLS AND AREAS TO HIGHLIGHT:|QUANTIFICATION OPPORTUNITIES:|FINAL RECOMMENDATIONS:)', feedback_text, flags=re.IGNORECASE)
    current_section = None
    for part in parts:
        part = part.strip()
        if 'OVERALL IMPRESSION' in part.upper():
            current_section = 'overall_impression'
        elif 'SECTION-BY-SECTION FEEDBACK' in part.upper():
            current_section = 'section_feedback'
        elif 'MISSING SKILLS' in part.upper():
            current_section = 'missing_skills'
        elif 'QUANTIFICATION' in part.upper():
            current_section = 'quantification'
        elif 'FINAL RECOMMENDATIONS' in part.upper():
            current_section = 'final_recommendations'
        elif current_section and part:
            # Append subsequent text to the current section body
            sections[current_section] += part
    return sections

def parse_ai_sections(raw_response):
    """Parses structured AI career advice into displayable sections."""
    parts = re.split(r'##\s*(🎯 TOP 3 CAREER MATCHES|💪 SKILLS TO DEVELOP|📚 RECOMMENDED LEARNING PATH|🚀 NEXT 3 ACTION STEPS)', raw_response)
    colors = {
        '🎯 TOP 3 CAREER MATCHES': 'primary',
        '💪 SKILLS TO DEVELOP': 'success',
        '📚 RECOMMENDED LEARNING PATH': 'info',
        '🚀 NEXT 3 ACTION STEPS': 'warning'
    }
    sections = {}
    for i in range(1, len(parts), 2):
        if i+1 < len(parts):
            heading = parts[i]
            body = parts[i+1].strip()
            sections[heading] = {'content': body, 'color': colors.get(heading, 'secondary')}
    return sections

# -------------------- ROUTES --------------------
@app.route('/')
def home():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        if User.query.filter_by(email=email).first():
            flash('Email already registered.', 'danger')
            return redirect(url_for('register'))
        if User.query.filter_by(username=username).first():
            flash('Username already taken.', 'danger')
            return redirect(url_for('register'))
        user = User(username=username, email=email, password_hash=generate_password_hash(password))
        db.session.add(user)
        db.session.commit()
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password_hash, password):
            session['user_id'] = user.id
            session['username'] = user.username
            flash(f'Welcome back, {user.username}!', 'success')
            return redirect(url_for('dashboard'))
        flash('Invalid credentials.', 'danger')
    return render_template('login.html')

@app.route('/rate-recommendation/<int:rec_id>', methods=['POST'])
def rate_recommendation(rec_id):
    """Handles AJAX request to rate a recommendation."""
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': 'Authentication required'}), 401
    
    data = request.get_json()
    rating = data.get('rating')

    if rating is None or not 1 <= int(rating) <= 5:
        return jsonify({'success': False, 'message': 'Invalid rating value (must be 1-5)'}), 400

    recommendation = Recommendation.query.get(rec_id)
    
    # Security check: ensure the user owns the recommendation
    if not recommendation or recommendation.user_id != session['user_id']:
        return jsonify({'success': False, 'message': 'Recommendation not found or unauthorized'}), 404

    try:
        recommendation.rating = int(rating)
        db.session.commit()
        return jsonify({'success': True, 'message': 'Rating saved successfully!'})
    except Exception as e:
        db.session.rollback()
        logging.error(f"Error saving rating: {e}")
        return jsonify({'success': False, 'message': 'Database error occurred'}), 500


@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        flash('Please log in first.', 'warning')
        return redirect(url_for('login'))
    user = User.query.get(session['user_id'])
    
    # Calculate Profile Completeness
    profile_fields = [user.interests, user.skills, user.academic_background, user.career_goals]
    completed_fields = sum(1 for field in profile_fields if field and field.strip())
    profile_completeness = int((completed_fields / len(profile_fields)) * 100) if profile_fields else 0
    profile_status = "Complete" if profile_completeness == 100 else "Incomplete"
    recommendations_count = Recommendation.query.filter_by(user_id=user.id).count()
    placement_readiness = min(48 + (profile_completeness // 4) + (recommendations_count * 5), 100)
    
    # Calculate Average Rating
    avg_rating_query = db.session.query(db_func.avg(Recommendation.rating)).filter(
        Recommendation.user_id == user.id,
        Recommendation.rating.isnot(None)
    ).scalar()
    average_rating = round(avg_rating_query, 1) if avg_rating_query else 'N/A'

    return render_template('dashboard.html', user=user,
                           recommendations_count=recommendations_count,
                           profile_completeness=profile_completeness,
                           profile_status=profile_status,
                           placement_readiness=placement_readiness,
                           average_rating=average_rating)

@app.route('/career-advisor', methods=['GET', 'POST'])
def career_advisor():
    if 'user_id' not in session:
        flash('Please log in first.', 'warning')
        return redirect(url_for('login'))
    user = User.query.get(session['user_id'])
    result = None
    sections = {}
    total_recommendations = Recommendation.query.filter_by(user_id=user.id).count()
    if request.method == 'POST':
        interests = request.form['interests']
        skills = request.form['skills']
        academic = request.form['academic']
        career_goals = request.form.get('career_goals', '')
        language = request.form.get('language', 'en')
        
        # Update user profile with new input
        user.interests = interests
        user.skills = skills
        user.academic_background = academic
        user.career_goals = career_goals
        user.language = language
        db.session.commit()
        
        result = get_ai_career_advice(interests, skills, academic, career_goals, language)
        if not result.startswith("AI service error"):
            rec = Recommendation(user_id=user.id, ai_response=result)
            db.session.add(rec)
            db.session.commit()
            flash('AI recommendation generated successfully!', 'success')
        else:
            flash('AI service error occurred. Please try again later.', 'danger')
        sections = parse_ai_sections(result)
        total_recommendations = Recommendation.query.filter_by(user_id=user.id).count()
    return render_template('career_advisor.html', user=user, result=result, sections=sections, total_recommendations=total_recommendations)

@app.route('/skills-advisor')
def skills_advisor():
    if 'user_id' not in session:
        flash('Please log in first.', 'warning')
        return redirect(url_for('login'))
    return render_template('skills_advisor.html')

@app.route('/resume', methods=['GET', 'POST'])
def resume():
    if 'user_id' not in session:
        flash('Please log in to upload your resume.', 'warning')
        return redirect(url_for('login'))
    
    user = User.query.get(session['user_id'])
    parsed_feedback = None
    existing_resume = Resume.query.filter_by(user_id=user.id).order_by(Resume.created_at.desc()).first()

    if request.method == 'POST':
        if 'resume_file' not in request.files:
            flash('No file part in the request', 'danger')
            return redirect(request.url)
        
        file = request.files['resume_file']
        
        if file.filename == '':
            flash('No file selected', 'danger')
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            # Create upload folder if not exist
            os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            
            # Save the file temporarily
            try:
                file.save(filepath)
            except Exception as e:
                logging.error(f"Failed to save uploaded file: {e}")
                flash('File saving failed due to a server error.', 'danger')
                return redirect(request.url)

            # Extract text from PDF for AI feedback
            text = ""
            try:
                with open(filepath, 'rb') as f:
                    reader = PyPDF2.PdfReader(f)
                    for page in reader.pages:
                        text += page.extract_text() or ""
            except Exception as e:
                logging.error(f"PDF extraction failed: {e}")
                flash('Failed to read PDF file content. Please ensure the PDF is not encrypted or corrupt.', 'danger')
                # Clean up the saved file
                if os.path.exists(filepath):
                    os.remove(filepath)
                return redirect(request.url)
            
            # Clean up the temporary file immediately after reading
            if os.path.exists(filepath):
                os.remove(filepath)

            if not text.strip():
                flash('The PDF file contained no readable text. Please try a different file.', 'danger')
                return redirect(request.url)

            feedback = get_resume_feedback(text)
            
            if not feedback.startswith('AI service error'):
                # Save resume info and AI feedback in DB
                new_resume = Resume(user_id=user.id, resume_text=text, ai_feedback=feedback, created_at=datetime.utcnow())
                db.session.add(new_resume)
                db.session.commit()
                flash('Resume uploaded and feedback generated successfully!', 'success')
                existing_resume = new_resume # Update for display on this request
                parsed_feedback = parse_resume_feedback(feedback)
            else:
                flash('AI service error. Please try again later.', 'danger')
        else:
            flash('Only PDF files are allowed.', 'danger')
            return redirect(request.url)
    
    # Logic for GET request or after successful POST
    if existing_resume and existing_resume.ai_feedback and not parsed_feedback:
        parsed_feedback = parse_resume_feedback(existing_resume.ai_feedback)

    return render_template('resume.html', resume=existing_resume, feedback_sections=parsed_feedback)

@app.route('/history')
def history():
    if 'user_id' not in session:
        flash('Please log in first.', 'warning')
        return redirect(url_for('login'))
    recommendations = Recommendation.query.filter_by(user_id=session['user_id']).order_by(Recommendation.created_at.desc()).all()
    
    # Calculate Average Rating for History page
    avg_rating_query = db.session.query(db_func.avg(Recommendation.rating)).filter(
        Recommendation.user_id == session['user_id'],
        Recommendation.rating.isnot(None)
    ).scalar()
    average_rating = round(avg_rating_query, 1) if avg_rating_query else 'N/A'

    return render_template('history.html', recommendations=recommendations, average_rating=average_rating)

@app.route('/profile', methods=['GET', 'POST'])
def profile():
    if 'user_id' not in session:
        flash('Please log in first.', 'warning')
        return redirect(url_for('login'))
    user = User.query.get(session['user_id'])
    if request.method == 'POST':
        user.interests = request.form['interests']
        user.skills = request.form['skills']
        user.academic_background = request.form['academic']
        user.career_goals = request.form['career_goals']
        user.language = request.form.get('language', 'en')
        db.session.commit()
        flash('Profile updated successfully!', 'success')
        return redirect(url_for('profile'))
    return render_template('profile.html', user=user)

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully.', 'info')
    return redirect(url_for('home'))

@app.route('/jobs')
def jobs():
    if 'user_id' not in session:
        flash('Please log in first.', 'warning')
        return redirect(url_for('login'))
    jobs = Job.query.order_by(Job.posted_at.desc()).all()
    return render_template('jobs.html', jobs=jobs)

@app.route('/add-job', methods=['GET', 'POST'])
def add_job():
    if 'user_id' not in session:
        flash('Please log in first.', 'warning')
        return redirect(url_for('login'))
    if request.method == 'POST':
        title = request.form.get('title', '').strip()
        description = request.form.get('description', '').strip()
        if not title or not description:
            flash('Title and description are required.', 'danger')
            return redirect(url_for('add_job'))
        new_job = Job(title=title, description=description)
        db.session.add(new_job)
        db.session.commit()
        flash('Job added successfully!', 'success')
        return redirect(url_for('jobs'))
    return render_template('add_job.html')

@app.route('/resume-builder')
def resume_builder():
    if 'user_id' not in session:
        flash('Please login first.', 'warning')
        return redirect(url_for('login'))
    return render_template('resume_builder.html')

# -------------------- MOCK INTERVIEW ROUTE --------------------
@app.route('/mock-interview', methods=['GET', 'POST'])
def mock_interview():
    if 'user_id' not in session:
        flash('Please log in first.', 'warning')
        return redirect(url_for('login'))

    question = None
    feedback = None
    skill = request.form.get('skill') if request.method == 'POST' else None
    user_answer = request.form.get('answer') if request.method == 'POST' else None
    previous_question = request.form.get('question') if request.method == 'POST' else None

    model = genai.GenerativeModel("gemini-2.5-flash")

    if request.method == 'POST':
        if not previous_question:
            # Phase 1: Generate the first question based on the skill
            if skill:
                prompt = f"Generate a common interview question for the skill: {skill}"
                try:
                    question = model.generate_content(prompt).text.strip()
                except Exception as e:
                    logging.error(f"Interview question generation failed: {e}")
                    flash('Failed to generate question. Please try again.', 'danger')
            else:
                flash('Please provide a skill to generate interview questions.', 'danger')
        else:
            # Phase 2: Provide feedback on the previous answer and generate the next question
            feedback_prompt = f"""
You are an expert interview coach.

Question: {previous_question}
User's answer: {user_answer}

Provide constructive feedback highlighting strengths, areas to improve, and tips. Use clear markdown formatting (bolding, lists) in your response.
"""
            try:
                feedback = model.generate_content(feedback_prompt).text.strip()
            except Exception as e:
                logging.error(f"Interview feedback generation failed: {e}")
                feedback = "Unable to generate feedback at this time."

            if skill:
                next_prompt = f"Generate another interview question for the skill: {skill}. The previous question was '{previous_question}' and the user answered: '{user_answer}'. Ensure the new question builds on the previous topic or explores an adjacent concept."
                try:
                    question = model.generate_content(next_prompt).text.strip()
                except Exception as e:
                    logging.error(f"Next question generation failed: {e}")
                    # If next question fails, keep the feedback and prompt for a new skill start
                    question = None 

    return render_template('mock_interview.html', question=question, feedback=feedback, skill=skill)

# -------------------- INIT DB --------------------
def init_db():
    with app.app_context():
        db.create_all()

if __name__ == "__main__":
    init_db()
    app.run(debug=True)
