import os
import streamlit as st
import google.generativeai as genai
import json
from dotenv import load_dotenv
from neo4j import GraphDatabase
from streamlit_agraph import agraph, Node, Edge, Config
import pandas as pd

# =====================================================================
#  APP CONFIGURATION
# =====================================================================

# Load API keys from .env file
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Neo4j connection details
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "12345678"  # Your password

# Configure Streamlit page
st.set_page_config(
    page_title="Career Navigator AI",
    page_icon="🚀",
    layout="wide",
)

st.title("🚀 Career Navigator AI")
st.caption("A GNN-powered demo for career guidance and graph exploration.")


# =====================================================================
#  TAB 1: "FAKE IT" AI CHATBOT
# =====================================================================

# --- "Hollywood Demo" Fake Functions ---
# (Skipping these for brevity, they are the same as before)
def analyze_skill_gap(target_role: str):
    st.toast(f"🎬 [FAKE] Running SkillGapAnalyzer for {target_role}...")
    if target_role == "Data Engineer":
        return {"status": "success", "target_role": "Data Engineer",
                "missing_skills": ["Apache Spark", "Airflow", "Data Warehousing", "AWS"],
                "existing_skills": ["Python", "SQL", "Git"]}
    else:
        return {"status": "error", "message": "Role not found (This is a demo)"}


def optimize_learning_path(missing_skills: list):
    st.toast("🎬 [FAKE] Running LearningPathOptimizer...")
    return {"status": "success", "learning_path": [
        {"skill": "Apache Spark", "courses": ["Intro to Spark"], "projects": ["Spark Mini-Project"]},
        {"skill": "Airflow", "courses": ["Data Pipelines with Airflow"], "projects": ["ETL Orchestrator"]},
        {"skill": "Data Warehousing", "courses": ["Big Data Foundations"], "projects": ["Build a-Mini Warehouse"]},
        {"skill": "AWS", "courses": ["AWS S3 & Redshift Basics"], "projects": ["Cloud Data Pipeline"]}]}


def predict_career_path():
    st.toast("🎬 [FAKE] Running CareerPredictor...")
    return {"status": "success", "predictions": [{"next_role": "Senior Data Engineer", "frequency": 50},
                                                 {"next_role": "Analytics Engineer", "frequency": 35},
                                                 {"next_role": "ML Engineer", "frequency": 20}]}


def find_collaborator(skills: list, branch: str = None):
    st.toast("🎬 [FAKE] Running Matchmaker...")
    return {"status": "success", "matches": [{"name": "Priya Sharma", "branch": "Computer Science", "similarity": 0.91},
                                             {"name": "Rohan Gupta", "branch": "Information Technology",
                                              "similarity": 0.88},
                                             {"name": "Aisha Khan", "branch": "Computer Science", "similarity": 0.85}]}


# --- AI Model and Tool Configuration ---
tools = [
    genai.protos.Tool(
        function_declarations=[
            genai.protos.FunctionDeclaration(name="analyze_skill_gap",
                                             description="Use this when a user wants to know what skills they are missing for a new job.",
                                             parameters=genai.protos.Schema(type=genai.protos.Type.OBJECT, properties={
                                                 "target_role": genai.protos.Schema(type=genai.protos.Type.STRING)},
                                                                            required=["target_role"])),
            genai.protos.FunctionDeclaration(name="optimize_learning_path",
                                             description="Use this when a user has a list of missing skills and wants a plan to learn them.",
                                             parameters=genai.protos.Schema(type=genai.protos.Type.OBJECT, properties={
                                                 "missing_skills": genai.protos.Schema(type=genai.protos.Type.ARRAY,
                                                                                       items=genai.protos.Schema(
                                                                                           type=genai.protos.Type.STRING))},
                                                                            required=["missing_skills"])),
            genai.protos.FunctionDeclaration(name="predict_career_path",
                                             description="Predicts the user's next likely career steps based on their current role.",
                                             parameters=genai.protos.Schema(type=genai.protos.Type.OBJECT,
                                                                            properties={})),
            genai.protos.FunctionDeclaration(name="find_collaborator",
                                             description="Finds other people (collaborators) based on a list of skills or academic branch.",
                                             parameters=genai.protos.Schema(type=genai.protos.Type.OBJECT, properties={
                                                 "skills": genai.protos.Schema(type=genai.protos.Type.ARRAY,
                                                                               items=genai.protos.Schema(
                                                                                   type=genai.protos.Type.STRING)),
                                                 "branch": genai.protos.Schema(type=genai.protos.Type.STRING)},
                                                                            required=["skills"])),
        ]
    )
]
available_functions = {"analyze_skill_gap": analyze_skill_gap, "optimize_learning_path": optimize_learning_path,
                       "predict_career_path": predict_career_path, "find_collaborator": find_collaborator}


@st.cache_resource
def init_ai_model():
    if not GOOGLE_API_KEY:
        st.error("GOOGLE_API_KEY not found. Please set it in your .env file.")
        return None
    genai.configure(api_key=GOOGLE_API_KEY)
    return genai.GenerativeModel('gemini-1.5-flash', tools=tools)


# =====================================================================
#  TAB 2: NEO4J KNOWLEDGE GRAPH EXPLORER (MODIFIED)
# =====================================================================

@st.cache_resource
def init_neo4j_driver():
    """Initializes and caches the Neo4j driver."""
    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        driver.verify_connectivity()
        return driver
    except Exception as e:
        st.error(f"Failed to connect to Neo4j: {e}")
        return None


# --- NEW DEBUG FUNCTION ---
def debug_show_databases(driver):
    """Runs 'SHOW DATABASES' and returns a DataFrame."""
    try:
        with driver.session(database="system") as session:  # Must connect to 'system' to see all DBs
            result = session.run("SHOW DATABASES")
            df = pd.DataFrame([dict(record) for record in result])
            return df
    except Exception as e:
        st.error(f"Failed to show databases: {e}")
        return pd.DataFrame()


# --- MODIFIED get_graph_data FUNCTION ---
def get_graph_data(driver, query, database_name):
    """
    Runs a Cypher query on a SPECIFIC database and converts results for agraph.
    """
    nodes = []
    edges = []
    node_ids = set()

    # This is the critical change: using the user-provided database_name
    try:
        with driver.session(database=database_name) as session:
            result = session.run(query)

            for record in result:
                if 'n' in record and 'm' in record and 'r' in record:
                    n, m, r = record['n'], record['m'], record['r']
                    if n.element_id not in node_ids:
                        node_ids.add(n.element_id);
                        nodes.append(
                            Node(id=n.element_id, label=n.get("name", list(n.labels)[0]), group=list(n.labels)[0],
                                 title=json.dumps(dict(n.items()), indent=2)))
                    if m.element_id not in node_ids:
                        node_ids.add(m.element_id);
                        nodes.append(
                            Node(id=m.element_id, label=m.get("name", list(m.labels)[0]), group=list(m.labels)[0],
                                 title=json.dumps(dict(m.items()), indent=2)))
                    edges.append(Edge(source=n.element_id, target=m.element_id, label=type(r).__name__))
                elif 'n' in record:
                    n = record['n']
                    if n.element_id not in node_ids:
                        node_ids.add(n.element_id);
                        nodes.append(
                            Node(id=n.element_id, label=n.get("name", list(n.labels)[0]), group=list(n.labels)[0],
                                 title=json.dumps(dict(n.items()), indent=2)))

        return nodes, edges
    except Exception as e:
        st.error(f"Query failed on database '{database_name}': {e}")
        return [], []


# =====================================================================
#  MAIN APP LAYOUT (TABS)
# =====================================================================

tab1, tab2 = st.tabs(["🤖 AI Mentor Chatbot", "🌐 Knowledge Graph Explorer"])

# --- Chatbot Tab Implementation ---
with tab1:
    st.header("🤖 AI Mentor Chatbot")
    st.markdown("Ask me what you should do to become a **Data Engineer**! (This is a self-contained demo)")
    model = init_ai_model()
    if model:
        if "chat" not in st.session_state:
            st.session_state.chat = model.start_chat(history=[])
        for msg in st.session_state.chat.history:
            role = "user" if msg.role == "user" else "assistant"
            st.chat_message(role).markdown(msg.parts[0].text)
        if prompt := st.chat_input("What should I do to become a Data Engineer?"):
            st.chat_message("user").markdown(prompt)
            try:
                response = st.session_state.chat.send_message(prompt)
                if response.parts[0].function_call:
                    function_call = response.parts[0].function_call
                    function_name, function_args = function_call.name, {key: value for key, value in
                                                                        function_call.args.items()}
                    function_response_dict = available_functions[function_name](**function_args)
                    response = st.session_state.chat.send_message(genai.protos.Part(
                        function_response={"name": function_name, "response": function_response_dict}))
                st.chat_message("assistant").markdown(response.parts[0].text)
            except Exception as e:
                st.error(f"An error occurred: {e}")
    else:
        st.error("AI Model could not be initialized. Check API key.")

# --- Knowledge Graph Tab Implementation (MODIFIED) ---
with tab2:
    st.header("🌐 Live Knowledge Graph Explorer")
    st.markdown("Explore the *actual* data in your Neo4j database.")

    driver = init_neo4j_driver()

    if driver:
        # --- NEW DEBUG BUTTON ---
        st.subheader("Database Diagnosis")
        if st.button("Show All Available Databases"):
            with st.spinner("Querying system database..."):
                db_df = debug_show_databases(driver)
                st.dataframe(db_df)
                st.info(
                    "Find your database in the 'name' column above (e.g., 'neo4j', 'CareerGraph') and enter it below.")

        st.divider()
        st.subheader("Graph Query")

        # --- NEW DATABASE NAME INPUT ---
        db_name = st.text_input("Database Name:", "neo4j")

        default_query = "MATCH (n)-[r]->(m) RETURN n, r, m LIMIT 25"
        query = st.text_area("Enter Cypher Query:", default_query, height=100)

        if st.button("Run Query"):
            if not db_name:
                st.error("Please enter a Database Name.")
            else:
                with st.spinner(f"Querying '{db_name}' and building graph..."):
                    nodes, edges = get_graph_data(driver, query, db_name)

                    if not nodes:
                        st.warning("Query returned no graph data to display.")
                    else:
                        config = Config(width=1000, height=700, directed=True, nodeHighlightBehavior=True,
                                        highlight=True, collapsible=True, node={'labelProperty': 'label'},
                                        link={'labelProperty': 'label', 'renderLabel': True})
                        agraph(nodes=nodes, edges=edges, config=config)
    else:
        st.error("Failed to connect to Neo4j. Is the database running?")