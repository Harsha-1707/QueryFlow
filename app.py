import streamlit as st
import os
import time
import tempfile
import pandas as pd
from dotenv import load_dotenv
from rag_modules import RAGPipeline
from data_loader import AQIDataLoader
from eval_metrics import RAGEvaluator
from langchain_community.document_loaders import PyMuPDFLoader, CSVLoader, TextLoader

load_dotenv()

# --- Page Configuration ---
st.set_page_config(
    page_title="QueryFlow Pro: Intelligence Suite",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Premium CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }

    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #020617 100%);
        color: #f8fafc;
    }

    .stButton>button {
        background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3);
        width: 100%;
    }

    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(139, 92, 246, 0.5);
        color: white;
    }

    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        margin-bottom: 1rem;
    }

    h1, h2, h3 {
        background: linear-gradient(to right, #38bdf8, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
    
    .stTextInput>div>div>input, .stFileUploader>div>div {
        background: rgba(15, 23, 42, 0.6) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        color: #f8fafc !important;
        border-radius: 8px !important;
    }
    
    .metric-value {
        font-size: 1.8rem;
        font-weight: 800;
        color: #38bdf8;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .suggested-chip {
        display: inline-block;
        background: rgba(56, 189, 248, 0.1);
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-radius: 20px;
        padding: 4px 12px;
        margin: 4px;
        font-size: 0.85rem;
        cursor: pointer;
        transition: all 0.3s ease;
    }
    .suggested-chip:hover {
        background: rgba(56, 189, 248, 0.2);
        border-color: rgba(56, 189, 248, 0.5);
    }
</style>
""", unsafe_allow_html=True)

# --- App Logic ---
st.markdown("<div style='text-align: center; margin-bottom: 2rem;'><h1>🌊 QueryFlow Pro</h1><p style='color: #94a3b8; font-size: 1.2rem;'>Next-Gen Retrieval Augmented Generation Intelligence Suite</p></div>", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag_pipeline" not in st.session_state:
    st.session_state.rag_pipeline = RAGPipeline()
    st.session_state.initialized = False
    
if "latency_history" not in st.session_state:
    st.session_state.latency_history = []

# --- Sidebar ---
with st.sidebar:
    st.markdown("<h3>⚙️ Control Center</h3>", unsafe_allow_html=True)
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    
    datasource_type = st.radio("Select Data Source Type", ["Pre-configured", "Upload Custom Document"])
    
    docs = None
    
    dataset_map = {
        "HR Policy (PDF)": "data_files/jp-morgan-chase-code-of-conduct-policy.pdf",
        "Kaggle AQI Dataset (CSV)": "csv",
        "Global Tech HR Policy (TXT)": "data_files/global_tech_hr_policy_2026.txt",
        "Employee Benefits (TXT)": "data_files/employee_benefits_guide.txt",
        "Incident Playbook (MD)": "data_files/incident_response_playbook.md"
    }
    
    suggested_questions = {
        "HR Policy (PDF)": ["What is the internet usage policy?", "What are the rules on external trading?"],
        "Kaggle AQI Dataset (CSV)": ["What was the AQI in Delhi on Jan 1st?", "Which city had the best air quality?"],
        "Global Tech HR Policy (TXT)": ["What is the hybrid work model?", "What are Class-A violations?"],
        "Employee Benefits (TXT)": ["Tell me about the 401(k) matching.", "What is the gym membership stipend?"],
        "Incident Playbook (MD)": ["How to handle a P0 database failure?", "What is the immediate action for latency?"]
    }
    
    if datasource_type == "Pre-configured":
        dataset_choice = st.selectbox("Select Target Knowledge Base", list(dataset_map.keys()))
        if st.button("Synchronize Pipeline"):
            with st.spinner("Initializing Hybrid Search..."):
                target = dataset_map[dataset_choice]
                if target == "csv":
                    loader = AQIDataLoader()
                    docs = loader.get_documents()
                elif os.path.exists(target):
                    if target.endswith('.pdf'):
                        loader = PyMuPDFLoader(target)
                    elif target.endswith('.txt') or target.endswith('.md'):
                        loader = TextLoader(target)
                    docs = loader.load()
                else:
                    st.error(f"Target file {target} not found.")
    else:
        uploaded_file = st.file_uploader("Upload PDF, CSV, or Text", type=['pdf', 'csv', 'txt', 'md'])
        if uploaded_file is not None and st.button("Process & Synchronize"):
            with st.spinner("Analyzing Document & Building Vector Index..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name
                
                try:
                    if uploaded_file.name.endswith('.pdf'):
                        loader = PyMuPDFLoader(tmp_path)
                    elif uploaded_file.name.endswith('.csv'):
                        loader = CSVLoader(tmp_path)
                    elif uploaded_file.name.endswith('.txt') or uploaded_file.name.endswith('.md'):
                        loader = TextLoader(tmp_path)
                    docs = loader.load()
                except Exception as e:
                    st.error(f"Error loading document: {e}")
                finally:
                    os.unlink(tmp_path)
                    
    if docs:
        try:
            st.session_state.rag_pipeline.initialize_vector_store(docs)
            st.session_state.initialized = True
            st.session_state.current_dataset = dataset_choice if datasource_type == "Pre-configured" else "Custom Upload"
            st.success("✅ Knowledge Base Synchronized!")
            st.balloons()
        except Exception as e:
            st.error(f"Failed to initialize vector store: {e}")
            
    st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.initialized:
        st.markdown("<h3>📊 Performance Hub</h3>", unsafe_allow_html=True)
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        avg_latency = sum(st.session_state.latency_history) / len(st.session_state.latency_history) if st.session_state.latency_history else 0
        st.markdown(f"<div><span class='metric-label'>Avg Latency</span><br><span class='metric-value'>{avg_latency:.2f}s</span></div>", unsafe_allow_html=True)
        
        if len(st.session_state.latency_history) > 1:
            st.line_chart(st.session_state.latency_history[-10:], height=100)
            
        st.markdown(f"<div style='margin-top: 1rem;'><span class='metric-label'>Retriever Status</span><br><span class='metric-value' style='color: #4ade80;'>Active</span></div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    st.divider()
    st.caption("🌊 QueryFlow Pro v2.0 • Mistral AI")

# --- Chat Interface ---
chat_container = st.container()

with chat_container:
    if not st.session_state.messages:
        col1, col2, col3 = st.columns([1,3,1])
        with col2:
            st.markdown("<div class='glass-card' style='text-align: center;'>", unsafe_allow_html=True)
            st.markdown("<h3>Enterprise Intelligence Redefined</h3>", unsafe_allow_html=True)
            st.write("Specialized RAG pipeline optimized for high-precision retrieval across HR policies and technical documentation.")
            
            if st.session_state.initialized and hasattr(st.session_state, 'current_dataset'):
                dataset = st.session_state.current_dataset
                if dataset in suggested_questions:
                    st.markdown("<p style='font-size: 0.9rem; color: #94a3b8; margin-top: 1rem;'>Suggested Questions:</p>", unsafe_allow_html=True)
                    for q in suggested_questions[dataset]:
                        st.markdown(f"<div class='suggested-chip'>{q}</div>", unsafe_allow_html=True)
            else:
                st.info("👈 Initialize a dataset in the Control Center to begin.")
            st.markdown("</div>", unsafe_allow_html=True)
            
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if "confidence" in message:
                confidence = message["confidence"]
                conf_color = "#4ade80" if confidence > 0.7 else "#facc15" if confidence > 0.4 else "#f87171"
                st.markdown(f"""
                <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 10px;">
                    <div style="flex-grow: 1; height: 4px; background: rgba(255,255,255,0.05); border-radius: 2px;">
                        <div style="width: {confidence*100}%; height: 100%; background: {conf_color};"></div>
                    </div>
                    <span style="color: {conf_color}; font-size: 0.7rem;">{confidence*100:.0f}%</span>
                </div>
                """, unsafe_allow_html=True)
            st.markdown(message["content"])

if prompt := st.chat_input("Ask about policies, benefits, or response playbooks..."):
    if not st.session_state.initialized:
        st.warning("⚠️ Please synchronize a knowledge base from the sidebar first.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Synthesizing answer..."):
                start_time = time.time()
                try:
                    result = st.session_state.rag_pipeline.query(prompt)
                    latency = time.time() - start_time
                    st.session_state.latency_history.append(latency)
                    
                    answer = result["answer"]
                    confidence = result["confidence"]
                    
                    # Confidence Visual
                    conf_color = "#4ade80" if confidence > 0.7 else "#facc15" if confidence > 0.4 else "#f87171"
                    st.markdown(f"""
                    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 10px;">
                        <div style="flex-grow: 1; height: 8px; background: rgba(255,255,255,0.1); border-radius: 4px; overflow: hidden;">
                            <div style="width: {confidence*100}%; height: 100%; background: {conf_color}; transition: width 0.5s ease-out;"></div>
                        </div>
                        <span style="color: {conf_color}; font-weight: 800; font-size: 0.8rem;">{confidence*100:.1f}% Confidence</span>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown(answer)
                    st.caption(f"⏱️ Response generated in {latency:.2f}s")
                    st.session_state.messages.append({"role": "assistant", "content": answer, "confidence": confidence})
                    st.rerun() # Refresh to update the latency chart
                except Exception as e:
                    st.error(f"An error occurred: {e}")

