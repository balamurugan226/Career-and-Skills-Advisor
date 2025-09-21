import os
from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime
import logging
import google.generativeai as genai
from markupsafe import Markup
import re
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_flask_secret_key_here'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///ai_career_advisor.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Google Gemini API Key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable not set. Please set it in your .env file.")
genai.configure(api_key=GEMINI_API_KEY)

# Models
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    interests = db.Column(db.Text)
    skills = db.Column(db.Text)
    academic_background = db.Column(db.Text)
    career_goals = db.Column(db.Text)
    language = db.Column(db.String(10), default="en")  # en=English, ta=Tamil
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    recommendations = db.relationship('Recommendation', backref='user', lazy=True)

class Recommendation(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    ai_response = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    rating = db.Column(db.Integer)

# Template filter
@app.template_filter('nl2br')
def nl2br(text):
    return Markup(text.replace('\n', '<br>'))

# Generate AI Career Advice
def get_ai_career_advice(interests, skills, academic, goals, language="en"):
    lang_msg = "Provide the answer in English." if language=="en" else "Answer in Tamil language."
    prompt = f"""
You are an expert career advisor. Provide clear, actionable advice.

Student Profile:
- Interests: {interests}
- Skills: {skills}
- Academic Background: {academic}
- Career Goals: {goals or 'Not specified'}

Please provide the response in this format:
- Top 3 career matches
- Skills to develop
- Recommended learning path
- Next 3 action steps

{lang_msg}
"""
    try:
        model = genai.GenerativeModel('gemini-1.5-flash')
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        logging.error("Gemini API call failed:", exc_info=True)
        return "AI service error occurred. Please try again later."

# Parse AI sections
def parse_ai_sections(raw_response):
    parts = re.split(r'##\s*(🎯 TOP 3 CAREER MATCHES|💪 SKILLS TO DEVELOP|📚 RECOMMENDED LEARNING PATH|🚀 NEXT 3 ACTION STEPS)', raw_response)
    colors = {
        '🎯 TOP 3 CAREER MATCHES': 'primary',
        '💪 SKILLS TO DEVELOP': 'success',
        '📚 RECOMMENDED LEARNING PATH': 'info',
        '🚀 NEXT 3 ACTION STEPS': 'warning'
    }
    sections = {}
    for i in range(1, len(parts), 2):
        heading = parts[i]
        body = parts[i+1].strip()
        sections[heading] = {'content': body, 'color': colors.get(heading, 'secondary')}
    return sections

# Routes
@app.route('/')
def home():
    if 'user_id' in session:
        return redirect(url_for('career_advisor'))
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
            return redirect(url_for('career_advisor'))
        flash('Invalid credentials.', 'danger')
    return render_template('login.html')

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

@app.route('/ask-question', methods=['POST'])
def ask_question():
    data = request.get_json()
    question = data.get('question', '').strip()
    if not question:
        return jsonify({'answer': 'Please enter a question.'})
    user_id = session.get('user_id')
    context = ""
    if user_id:
        user = User.query.get(user_id)
        context = f"User profile: interests={user.interests}, skills={user.skills}, academic_background={user.academic_background}, career_goals={user.career_goals}"
    prompt = f"You are a helpful career advisor.\n{context}\nQuestion: {question}\nAnswer briefly and clearly."
    try:
        model = genai.GenerativeModel('gemini-1.5-flash')
        response = model.generate_content(prompt)
        return jsonify({'answer': response.text})
    except Exception as e:
        logging.error("Ask question error:", exc_info=True)
        return jsonify({'answer': "Sorry, I couldn't answer that right now."})

@app.route('/history')
def history():
    if 'user_id' not in session:
        flash('Please log in first.', 'warning')
        return redirect(url_for('login'))
    recommendations = Recommendation.query.filter_by(user_id=session['user_id']).order_by(Recommendation.created_at.desc()).all()
    return render_template('history.html', recommendations=recommendations)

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

def init_db():
    with app.app_context():
        db.create_all()

if __name__ == '__main__':
    init_db()
    app.run(debug=True)
