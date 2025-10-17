import streamlit as st
import pandas as pd
import numpy as np
import nltk
import warnings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
import seaborn as sns
import matplotlib.pyplot as plt
import os
from bs4 import BeautifulSoup
import PyPDF2
import re
from collections import Counter

# --- Configuration ---
st.set_page_config(
    page_title="Job Recommendation System",
    page_icon=":briefcase:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Styling ---
st.markdown(
    """
    <style>
    /* Overall Theme */
    body {
        background-color: #f7f7f7; /* Light gray background for a clean look */
        color: #333333;
        font-family: 'Arial', sans-serif; /* Professional font */
    }

    /* Title */
    .title {
        color: #0056b3; /* Darker blue for a professional title */
        font-size: 3em;
        text-align: center;
        margin-bottom: 0.75em;
        font-weight: bold;
    }

    /* Header */
    .header {
        color: #218838; /* Darker green for headers */
        font-size: 2.2em;
        margin-top: 1.2em;
        margin-bottom: 0.4em;
        border-bottom: 2px solid #ddd; /* Subtle header underline */
        padding-bottom: 0.2em;
    }

    /* Subheader */
    .subheader {
        color: #137cbd; /* Darker teal for subheaders */
        font-size: 1.7em;
        margin-top: 0.8em;
        margin-bottom: 0.4em;
        font-weight: 500;
    }

    /* Text */
    .text {
        font-size: 1.15em;
        line-height: 1.7;
        color: #444; /* Slightly darker text for better readability */
    }

    /* Sidebar */
    [data-testid="stSidebarNav"] {
        background-color: #343a40; /* Dark gray sidebar */
        color: #ffffff;
    }

    [data-testid="stSidebarNav"]::before {
        content: "Job Finder Pro";
        margin-left: 20px;
        margin-top: 20px;
        font-size: 30px;
        position: relative;
        font-weight: bold;
        color: #ffc107; /* Yellow-gold sidebar title */
    }

    [data-testid="stSidebarUser    Content"],
    [data-testid="stSidebarForm"] {
        border-top: 1px solid #ffffff;
    }

    /* Dataframe */
    .dataframe {
        background-color: #ffffff;
        border: 1px solid #cccccc;
        border-radius: 5px;
        padding: 0.75em;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1); /* Subtle shadow for dataframes */
    }

    /* Warning */
    .warning {
        color: #d32f2f; /* A more noticeable warning color */
        font-size: 1.2em;
        font-weight: bold;
    }

    /* Job Details */
    .detail-container {
        border-radius: 7px;
        padding: 0.75em;
        margin-bottom: 0.5em;
        background-color: #fff; /* White background for job details */
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.08); /* Subtle shadow */
    }

    .detail-label {
        font-weight: bold;
        color: #333;
    }

    .detail-value {
        color: #555;
    }

    /* Search Input Label */
    .stTextInput > label {
        color: #222 !important; /* Darker label color */
        padding: 4px;
        border-radius: 4px;
        background-color: transparent !important;
        font-weight: 500;
    }

    /* Search Input Box */
    .stTextInput > div > div > input {
        border: 1px solid #888; /* Refined border color */
        border-radius: 5px;
        padding: 0.6em;
        font-size: 1em;
    }

    /* Expander Styling */
    details {
        margin-bottom: 0.7em;
        border: 1px solid #bcd2e8; /* Soft blue border */
        border-radius: 6px;
        padding: 0.6em;
        background-color: #e7eff6; /* Very light blue background */
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.07);
        transition: all 0.3s ease;
    }

    details:hover {
        border-color: #74a0d1;
        box-shadow: 0 2px 5px rgba(0, 0, 0, 0.1);
    }

    details > summary {
        list-style: none;
        cursor: pointer;
        padding: 0.5em;
        font-weight: 600;
        color: #333;
    }

    details > summary::marker {
        display: none;
    }

    details[open] {
        background-color: #fff;
        border-color: #74a0d1;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.12);
    }

    details[open] > summary {
        border-bottom: 1px solid #ccc;
    }

    details .detail-value {
        padding: 0.6em;
        color: #555;
    }

    details > summary::before {
        content: '▶';
        font-size: 0.8em;
        color: #4979b8; /* Medium blue for the arrow */
        margin-right: 0.4em;
        transition: transform 0.3s ease-in-out;
        display: inline-block;
        vertical-align: middle;
    }

    details[open] > summary::before {
        transform: rotate(90deg);
    }

    /* Skill pills */
    .skill-pill {
        display: inline-block;
        padding: 0.35em 0.8em;
        margin: 0.3em;
        border-radius: 1.2em;
        background-color: #e9ecef; /* Very light gray */
        color: #333;
        font-size: 0.9em;
        cursor: pointer;
        transition: background-color 0.3s, color 0.3s;
    }

    .skill-pill:hover {
        background-color: #a6c8e3; /* Light blue on hover */
        color: #000;
    }

    /*Table Header*/
    thead tr th {
        background-color: #343a40 !important;
        color: white !important;
        font-weight: bold !important;
    }

    /* Table Body */
    tbody tr:nth-child(even) {
        background-color: #f2f2f2 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Suppress warnings
warnings.simplefilter('ignore')

# Download necessary NLTK resources
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

apps_file_path = "Dataset/apps.tsv"
user_history_file_path = "Dataset/user_history.tsv"
jobs_file_path = "E:/project13/Dataset/Book1.csv"  
users_file_path = "Dataset/users.tsv"
test_users_file_path = "Dataset/test_users.tsv"


def remove_html_tags(text):
    """Removes HTML tags from a string."""
    if not isinstance(text, str):
        return text
    soup = BeautifulSoup(text, "html.parser")
    return soup.get_text(separator=" ")

def clean_text(text):
    """Removes HTML tags and special characters like \r and \n from a string."""
    if not isinstance(text, str):
        return text
    text = remove_html_tags(text)  # Remove HTML tags first
    text = text.replace('\r', '').replace('\n', ' ')  # Remove \r and \n, replace with space
    return text

@st.cache_data
def load_data():
    """Loads the datasets."""
    try:
        apps = pd.read_csv(apps_file_path, delimiter='\t', encoding='utf-8')
        user_history = pd.read_csv(user_history_file_path, delimiter='\t', encoding='utf-8')
        jobs = pd.read_csv(jobs_file_path, delimiter=',', encoding='utf-8', on_bad_lines='skip')  # Ensure no row limit
        users = pd.read_csv(users_file_path, delimiter='\t', encoding='utf-8')
        test_users = pd.read_csv(test_users_file_path, delimiter='\t', encoding='utf-8')

        # Apply cleaning to 'Description' and 'Requirements' columns in 'jobs'
        if jobs is not None and 'Description' in jobs.columns and 'Requirements' in jobs.columns:
            jobs['Description'] = jobs['Description'].astype(str).apply(clean_text)
            jobs['Requirements'] = jobs['Requirements'].astype(str).apply(clean_text)

        print("All datasets loaded successfully.")
        return apps, user_history, jobs, users, test_users
    except FileNotFoundError as e:
        st.error(f"Error loading dataset: {e}. Please make sure the data files are in the correct location.")
        return None, None, None, None, None

@st.cache_data
def load_jobs_data(file_path):
    """Loads the jobs dataset."""
    try:
        jobs = pd.read_csv(file_path, delimiter=',', encoding='utf-8', on_bad_lines='skip')
        # Basic data cleaning (handle missing values by filling with empty string)
        jobs = jobs.fillna('')

        # Check if 'Description' and 'Requirements' columns exist before processing
        if 'Description' in jobs.columns and 'Requirements' in jobs.columns:
            # Apply cleaning to 'Description' and 'Requirements' columns
            jobs['Description'] = jobs['Description'].astype(str).apply(clean_text)
            jobs['Requirements'] = jobs['Requirements'].astype(str).apply(clean_text)

            # Combine title, description, and requirements for content-based filtering
            jobs['combined_text'] = jobs['Title'] + ' ' + jobs['Description'] + ' ' + jobs['Requirements']
        else:
            # Handle the case where 'Description' or 'Requirements' columns are missing
            st.warning("Warning: 'Description' or 'Requirements' column(s) missing in jobs dataset.")
            jobs['combined_text'] = jobs['Title']  # Just use the title if other columns are missing

        return jobs
    except FileNotFoundError:
        st.error(f"Error: File not found at {file_path}")
        return None

def create_tfidf_matrix(jobs):
    """Creates a TF-IDF matrix from the combined text data."""
    tfidf_vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf_vectorizer.fit_transform(jobs['combined_text'])
    return tfidf_matrix, tfidf_vectorizer

def get_job_recommendations(job_title, jobs, tfidf_matrix, tfidf_vectorizer, top_n=5):
    """
    Recommends similar jobs based on a given job title using TF-IDF.
    """
    try:
        # Find the index of the job
        idx = jobs[jobs['Title'].str.lower() == job_title.lower()].index[0]
    except IndexError:
        st.warning(f"Job '{job_title}' not found. Please check the title.")
        return pd.DataFrame()  # Return an empty DataFrame

    # Calculate cosine similarities
    cosine_similarities = linear_kernel(tfidf_matrix[idx], tfidf_matrix).flatten()

    # Get the indices of the top N most similar jobs
    related_job_indices = cosine_similarities.argsort()[:-top_n-2:-1]  # Avoid recommending the same job

    # Return the recommended jobs as a DataFrame
    recommended_jobs = jobs.iloc[related_job_indices]
    return recommended_jobs

# Function to extract text from PDF
def extract_text_from_pdf(uploaded_file):
    try:
        pdf_reader = PyPDF2.PdfReader(uploaded_file)
        text = ""
        for page in pdf_reader.pages:
            extracted_text = page.extract_text()
            if extracted_text:
                text += extracted_text + "\n"
        return text.strip() if text else "⚠ Unable to extract text from this PDF."
    except Exception as e:
        st.error(f"❌ Error reading PDF: {e}")
        return ""

def extract_skills(resume_text):
    """Extracts skills from resume text based on a predefined skills list."""
    # Predefined list of skills (this can be expanded)
    skills_list = [
        "python", "java", "c++", "javascript", "sql", "html", "css", "react", "node.js",
        "machine learning", "data analysis", "project management", "communication", "teamwork",
        "leadership", "agile", "devops", "cloud computing", "git", "docker", "tensorflow",
        "data mining", "natural language processing", "aws", "azure", "google cloud", "data visualization",
        "statistics", "deep learning", "big data", "hadoop", "spark", "etl", "database management",
        "software development", "testing", "qa", "ui/ux design", "cybersecurity", "network administration",
        "systems administration", "customer service", "sales", "marketing", "finance", "accounting",
        "human resources", "operations management", "supply chain management", "business analysis",
        "product management", "risk management", "compliance", "legal", "research", "writing", "editing",
        "graphic design", "video editing", "social media marketing", "seo", "sem", "project planning",
        "budgeting", "negotiation", "presentation skills", "problem solving", "critical thinking",
        "time management", "organization", "analytical skills", "programming", "database design",
        "web development", "mobile development", "api development", "data warehousing", "business intelligence",
        "blockchain", "iot", "artificial intelligence", "information technology", "it management",
        "computer science", "engineering", "mathematics", "physics", "chemistry", "biology", "medicine",
        "healthcare", "education", "teaching", "training", "coaching", "mentoring"
    ]

    # Normalize the resume text
    resume_text = resume_text.lower()

    # Extract skills found in the resume
    extracted_skills = [skill for skill in skills_list if skill in resume_text]

    return Counter(extracted_skills).most_common(15)

def recommend_jobs_from_resume(resume_text, job_data, selected_skills):
    """Recommends jobs based on keywords extracted from the resume AND selected skills."""
    if job_data is None or job_data.empty:
        st.warning("⚠ Job dataset is empty or not loaded properly.")
        return pd.DataFrame()

    resume_skills = [word for word, _ in extract_skills(resume_text)]
    all_skills = resume_skills + selected_skills  # combine the skills

    def calculate_match_score(row):
        """Calculates a match score based on how many skills are present in the job description/requirements."""
        description = str(row.get('Description', '')).lower()  # Safely get and lowercase description
        requirements = str(row.get('Requirements', '')).lower()  # Safely get and lowercase requirements
        return sum(1 for word in all_skills if word in description or word in requirements)

    job_data['match_score'] = job_data.apply(calculate_match_score, axis=1)

    recommended_jobs = job_data.sort_values(by='match_score', ascending=False).head(5)

    # Ensure 'JobID' is in the columns before selecting
    columns_to_display = ['JobID', 'Title', 'Company', 'Description', 'Requirements', 'City', 'State', 'Country', 'StartDate', 'match_score']
    available_columns = [col for col in columns_to_display if col in recommended_jobs.columns]  # Ensure each column exists

    return recommended_jobs[available_columns]


# Load the data
apps, user_history, jobs, users, test_users = load_data()

# Load data for the recommendation system
jobs_recommendation = load_jobs_data(jobs_file_path)

if jobs_recommendation is not None:
    # Create TF-IDF matrix
    tfidf_matrix, tfidf_vectorizer = create_tfidf_matrix(jobs_recommendation)
else:
    tfidf_matrix = None
    tfidf_vectorizer = None

# --- Sidebar Styling and Dataset Display ---
with st.sidebar:
    st.header("Datasets")

    # Dataset Selection with Icons
    selected_dataset = st.radio(
        "Choose a dataset:",
        options=[
            "Apps 🗂",
            "User     History 📜",
            "Jobs 💼",
            "Users 👤",
            "Test Users 🧪"
        ],
        index=0,
    )

    # Display selected dataset
    if selected_dataset == "Apps 🗂":
        if apps is not None:
            st.subheader("Apps Dataset")
            st.dataframe(apps)
        else:
            st.warning("Apps dataset not loaded.")
    elif selected_dataset == "User     History 📜":
        if user_history is not None:
            st.subheader("User     History Dataset")
            st.dataframe(user_history)
        else:
            st.warning("User     History dataset not loaded.")
    elif selected_dataset == "Jobs 💼":
        if jobs is not None:
            st.subheader("Jobs Dataset")
            st.dataframe(jobs)
        else:
            st.warning("Jobs dataset not loaded.")
    elif selected_dataset == "Users 👤":
        if users is not None:
            st.subheader("Users Dataset")
            st.dataframe(users)
        else:
            st.warning("Users dataset not loaded.")
    elif selected_dataset == "Test Users 🧪":
        if test_users is not None:
            st.subheader("Test Users Dataset")
            st.dataframe(test_users)
        else:
            st.warning("Test Users dataset not loaded.")

# --- Main Section ---
st.markdown("<h1 class='title'>Explore Career Opportunities 💼</h1>", unsafe_allow_html=True)

# Introduction Section
st.markdown("<h2 class='header'>Welcome to the Job Recommendation System</h2>", unsafe_allow_html=True)
st.markdown(
    """
    <div class='text'>
    Unleash your potential and discover exciting career paths with our intelligent job recommendation platform.
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2 = st.columns(2)
with col1:
    st.markdown("<h3 class='subheader'>Key Features</h3>", unsafe_allow_html=True)
    st.markdown(
        """
        <ul class='text'>
            <li><b>Personalized Job Recommendations:</b> Get job suggestions tailored to your skills and experience.</li>
            <li><b>Data-Driven Insights:</b> Explore comprehensive job market analysis and trends.</li>
            <li><b>Easy Job Search:</b> Find detailed information about various job openings.</li>
        </ul>
        """,
        unsafe_allow_html=True,
    )

    # Job Search Functionality by Title
    st.markdown("<h4 style='color: #e74c3c;'>Search for job details by title:</h4>", unsafe_allow_html=True)
    search_title = st.text_input(
        label="",
        value="",
        key="search_title",
        help="Enter a job title to find matching job details.",
        placeholder="e.g., Software Engineer",
        label_visibility="visible",
    )

    def find_job_details_by_title(title_to_search):
        """Finds and displays job details for jobs with the given title, and recommends similar jobs."""
        global jobs, jobs_recommendation, tfidf_matrix, tfidf_vectorizer  # Access the global DataFrames

        if jobs is None:
            st.error("Error: 'jobs' DataFrame is not loaded.")
            return

        if jobs_recommendation is None or tfidf_matrix is None or tfidf_vectorizer is None:
            st.error("Error: Recommendation engine components are not loaded.")
            return

        try:
            job = jobs[jobs['Title'].str.lower() == title_to_search.lower()].iloc[0]  # Selects the first matching row
        except IndexError:
            st.write(f"No jobs found with the title '{title_to_search}'.")
            return

        if not job.empty:
            # --- Job Details Display ---
            st.markdown("<h4 style='color: #e74c3c;'>Job Details</h4>", unsafe_allow_html=True)
            # --- Clean and format the text ---
            description = job['Description'] if 'Description' in job else "No Description Available"
            requirements = job['Requirements'] if 'Requirements' in job else "No Requirements Available"

            # -- Create Expander --
            st.markdown("""
            <style>
            details summary::before {
                content: '▶';
                font-size: 0.8em;
                color: #4979b8; /* Medium blue for the arrow */
                margin-right: 0.4em;
                transition: transform 0.3s ease-in-out;
                display: inline-block;
                vertical-align: middle;
            }
            details[open] summary::before {
                transform: rotate(90deg);
            }
            </style>
            """, unsafe_allow_html=True)

            with st.expander(label="Description"):
                st.markdown(f"<div class='detail-container'><span class='detail-value'>{description}</span></div>",
                            unsafe_allow_html=True)

            with st.expander(label="Requirements"):
                st.markdown(f"<div class='detail-container'><span class='detail-value'>{requirements}</span></div>",
                            unsafe_allow_html=True)

            # City, State, Country, Zip5
            st.markdown(f"<div class='detail-container'><span class='detail-label'>City:</span>  <span class='detail-value'>{job['City']}</span></div>",
                        unsafe_allow_html=True)
            st.markdown(f"<div class='detail-container'><span class='detail-label'>State:</span>  <span class='detail-value'>{job['State']}</span></div>",
                        unsafe_allow_html=True)
            st.markdown(f"<div class='detail-container'><span class='detail-label'>Country:</span>  <span class='detail-value'>{job['Country']}</span></div>",
                        unsafe_allow_html=True)
            st.markdown(f"<div class='detail-container'><span class='detail-label'>Zip5:</span>  <span class='detail-value'>{job['Zip5']}</span></div>",
                        unsafe_allow_html=True)


            # --- Job Recommendations ---
            st.markdown("<h4 style='color: #e74c3c;'>Recommended Jobs</h4>", unsafe_allow_html=True)
            if jobs_recommendation is not None and tfidf_matrix is not None and tfidf_vectorizer is not None:
                recommendations = get_job_recommendations(title_to_search, jobs_recommendation, tfidf_matrix, tfidf_vectorizer)

                if not recommendations.empty:
                    st.dataframe(recommendations[['Title', 'Description', 'City', 'State', 'Country']])  # Display relevant columns
                else:
                    st.write("No recommendations found.")
            else:
                st.write("Recommendation engine not available due to data loading issues.")

        else:
            st.write(f"No jobs found with the title '{title_to_search}'.")

    if search_title:
        find_job_details_by_title(search_title)

    # Resume-Based Job Recommendations
    st.markdown("<h3 class='subheader'>Get Recommendations Based on Your Resume</h3>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload Your Resume (TXT or PDF)", type=["txt", "pdf"], key="resume_upload")

    if uploaded_file is not None:
        st.write("Resume Uploaded Successfully!")

        # Extract text from resume
        if uploaded_file.type == "application/pdf":
            resume_text = extract_text_from_pdf(uploaded_file)
        else:
            resume_text = uploaded_file.read().decode("utf-8")

        # Extract and display skills using pills
        skills = extract_skills(resume_text)
        skill_options = [word for word, _ in skills]

        # Display skills as a list of clickable pills
        st.write("Extracted Skills from Resume:")
        st.write(", ".join(skill_options))  # shows extracted skills in list form

        # Recommend jobs based on selected skills
        if jobs is not None:
            recommended_jobs_resume = recommend_jobs_from_resume(resume_text, jobs.copy(), skill_options)  # passes extracted skills

            # Display recommended jobs
            if not recommended_jobs_resume.empty:
                st.write("Recommended Jobs Based on Your Skills:")
                st.dataframe(recommended_jobs_resume)
            else:
                st.warning("No matching jobs found based on your resume.")
        else:
            st.error("Jobs dataset not loaded.")

with col2:
    # Get the directory of the current script
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Construct the absolute path to the image
    image_path = os.path.join(script_dir, "Images/job.png")

    try:
        st.image(image_path, width=500)
    except FileNotFoundError:
        st.error(f"Image not found at: {image_path}")
    except Exception as e:
        st.error(f"Error displaying image: {e}")

# Data Exploration and Visualization
if jobs is not None and users is not None:
    st.markdown("<h2 class='header'>Data Exploration and Visualization</h2>", unsafe_allow_html=True)

    st.markdown("<h3 class='subheader'>Job Data Analysis :bar_chart:</h3>", unsafe_allow_html=True)

    st.markdown("<h4 style='color: #e74c3c;'>Job Openings by Country</h4>", unsafe_allow_html=True)
    Country_wise_job = jobs.groupby(['Country']).size().reset_index(name='Locationwise').sort_values(
        'Locationwise', ascending=False)
    fig_country, ax_country = plt.subplots(figsize=(10, 5))
    sns.barplot(x="Country", y="Locationwise", data=Country_wise_job, ax=ax_country, palette="viridis")
    ax_country.set_xticklabels(ax_country.get_xticklabels(), rotation=45, ha="right", color="#3498db")
    ax_country.set_title('Job Openings by Country', color="#3498db")
    plt.tight_layout()
    st.pyplot(fig_country)

    st.markdown("<h4 style='color: #e74c3c;'>Job Openings by State in the US</h4>", unsafe_allow_html=True)
    jobs_US = jobs.loc[jobs['Country'] == 'US']
    State_wise_job_US = jobs_US.groupby(['State']).size().reset_index(name='Locationwise').sort_values(
        'Locationwise', ascending=False)
    fig_state, ax_state = plt.subplots(figsize=(10, 5))
    sns.barplot(x="State", y="Locationwise", data=State_wise_job_US, ax=ax_state, palette="magma")
    ax_state.set_xticklabels(ax_state.get_xticklabels(), rotation=45, ha="right", color="#3498db")
    ax_state.set_title('Job Openings by State in the US', color="#3498db")
    plt.tight_layout()
    st.pyplot(fig_state)

    st.markdown("<h4 style='color: #e74c3c;'>Job Openings by City in the US</h4>", unsafe_allow_html=True)
    City_wise_location = jobs_US.groupby(['City']).size().reset_index(name='Locationwise').sort_values(
        'Locationwise', ascending=False)
    City_wise_location_th = City_wise_location.loc[City_wise_location['Locationwise'] >= 12]
    fig_city, ax_city = plt.subplots(figsize=(10, 5))
    sns.barplot(x="City", y="Locationwise", data=City_wise_location_th.head(50), ax=ax_city,
                palette="plasma")
    ax_city.set_xticklabels(ax_city.get_xticklabels(), rotation=45, ha="right", color="#3498db")
    ax_city.set_title('Job Openings by City in the US', color="#3498db")
    plt.tight_layout()
    st.pyplot(fig_city)

    st.markdown("<h2 class='header'>User     Data Analysis</h2>", unsafe_allow_html=True)
    st.markdown("<h3 class='subheader'>Job Seekers by Country :earth_africa:</h3>", unsafe_allow_html=True)
    users_training = users.loc[users['Split'] == 'Train'] if users is not None else None
    Country_wise_user = users_training.groupby(['Country']).size().reset_index(name='Locationwise').sort_values(
        'Locationwise', ascending=False)

    st.dataframe(Country_wise_user.head(10).style.highlight_max(axis=0), height=300)

    st.markdown("<h3 class='subheader'>Job Seekers by State in the US :</h3>", unsafe_allow_html=True)
    user_training_US = users_training.loc[users_training['Country'] == 'US']
    user_training_US_state_wise = user_training_US.groupby(['State']).size().reset_index(
        name='Locationwise_state').sort_values('Locationwise_state', ascending=False)
    user_training_US_th = user_training_US_state_wise.loc[
        user_training_US_state_wise['Locationwise_state'] >= 12]

    fig_user_state, ax_user_state = plt.subplots(figsize=(10, 5))
    sns.barplot(x="State", y="Locationwise_state", data=user_training_US_th.head(50), ax=ax_user_state,
                palette="cividis")
    ax_user_state.set_xticklabels(ax_user_state.get_xticklabels(), rotation=45, ha="right", color="#3498db")
    ax_user_state.set_title('Job Seekers by State in the US', color="#3498db")
    plt.tight_layout()
    st.pyplot(fig_user_state)

    st.markdown("<h3 class='subheader'>Job Seekers by City in the US :</h3>", unsafe_allow_html=True)
    user_training_US_city_wise = user_training_US.groupby(['City']).size().reset_index(
        name='Locationwise_city').sort_values('Locationwise_city', ascending=False)
    user_training_US_City_th = user_training_US_city_wise.loc[
        user_training_US_city_wise['Locationwise_city'] >= 12]
    fig_user_city, ax_user_city = plt.subplots(figsize=(10, 5))
    sns.barplot(x="City", y="Locationwise_city", data=user_training_US_City_th.head(50), ax=ax_user_city,
                palette="Spectral")
    ax_user_city.set_xticklabels(ax_user_city.get_xticklabels(), rotation=45, ha="right", color="#3498db")
    ax_user_city.set_title('Job Seekers by City in the US', color="#3498db")
    plt.tight_layout()
    st.pyplot(fig_user_city)
else:
    st.markdown("<p class='warning'>Data loading failed. Please check the file paths.</p>", unsafe_allow_html=True)