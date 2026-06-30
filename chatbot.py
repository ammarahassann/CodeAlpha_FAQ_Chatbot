import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Define FAQ dataset containing questions and predefined answers
faq_data = {
    "What is Artificial Intelligence?": 
        "Artificial Intelligence (AI) is the simulation of human intelligence processes by machines, especially computer systems.",
    "What are the requirements for this internship certificate?": 
        "To get the certificate, you must complete a minimum of 2 or 3 tasks from your domain and submit them via the form.",
    "How do I submit my completed tasks?": 
        "You need to upload your code to GitHub, post a video explanation on LinkedIn, and submit the links via the official WhatsApp group form.",
    "What programming language should I use?": 
        "Python is highly recommended for these Artificial Intelligence tasks due to its extensive library support like Streamlit and Scikit-learn.",
    "When is the deadline for project submission?": 
        "Please check your official WhatsApp group announcements or internship offer letter for the exact deadline dates."
}

faq_questions = list(faq_data.keys())

# Core NLP processing logic using TF-IDF and Cosine Similarity
def get_bot_response(user_query):
    if not user_query.strip():
        return "Please enter a valid question."
        
    # Vectorize texts to evaluate mathematical text similarity
    vectorizer = TfidfVectorizer()
    all_texts = faq_questions + [user_query]
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    
    # Calculate cosine similarity scores between the query and known FAQs
    similarity_scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])[0]
    
    # Determine the index with the highest matching configuration
    best_match_idx = similarity_scores.argmax()
    highest_score = similarity_scores[best_match_idx]
    
    # Apply threshold value to filter irrelevant queries
    if highest_score < 0.2:
        return "I am sorry, I cannot find a matching response in my current FAQs. Could you please rephrase?"
    
    matched_question = faq_questions[best_match_idx]
    return faq_data[matched_question]

# UI configuration for the web interface
st.set_page_config(page_title="AI FAQ Chatbot", page_icon="🤖")
st.title("🤖 NLP-Based FAQ Chatbot")
st.write("Ask any question regarding the program execution or domain details.")

user_input = st.text_input("Your Question:", placeholder="Type your question here...")

if st.button("Ask Bot 🚀"):
    response = get_bot_response(user_input)
    st.markdown("### Bot Response:")
    st.info(response)