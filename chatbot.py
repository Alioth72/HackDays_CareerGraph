import os
import google.generativeai as genai
import json
from dotenv import load_dotenv

# Load the .env file (for your GOOGLE_API_KEY)
load_dotenv()

# --- Your Configuration ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Check if the key is loaded
if not GOOGLE_API_KEY:
    print("🔥🔥🔥 FAILED TO LOAD GOOGLE_API_KEY. Please check your .env file.")
    exit()

genai.configure(api_key=GOOGLE_API_KEY)

# --- Mock User Database ---
# This is the profile we are faking the demo for
user_profile = {
    "user_id": 123,
    "current_role": "Software Engineer",
    "skills": ["Python", "SQL", "Git", "Flask"],
    "goals": ["Become a Data Engineer"]
}


# === "HOLLYWOOD DEMO" FAKE FUNCTIONS ===
# These functions bypass the recommender and return
# hard-coded data to make the demo work.
# =================================================

def analyze_skill_gap(target_role: str):
    """[FAKE] Compares user's profile against a target role."""
    print("--- 🎬 FAKE calling analyze_skill_gap ---")

    # We only care about the "Data Engineer" demo
    if target_role == "Data Engineer":
        return {
            "status": "success",
            "target_role": "Data Engineer",
            "missing_skills": ["Apache Spark", "Airflow", "Data Warehousing", "AWS"],
            "existing_skills": ["Python", "SQL", "Git"]  # From your user_profile
        }
    else:
        return {"status": "error", "message": "Role not found (This is a demo)"}


def optimize_learning_path(missing_skills: list):
    """[FAKE] Suggests courses and projects for missing skills."""
    print("--- 🎬 FAKE calling optimize_learning_path ---")

    # Just return a plausible-looking path
    return {
        "status": "success",
        "learning_path": [
            {"skill": "Apache Spark", "courses": ["Intro to Spark"], "projects": ["Spark Mini-Project"]},
            {"skill": "Airflow", "courses": ["Data Pipelines with Airflow"], "projects": ["ETL Orchestrator"]},
            {"skill": "Data Warehousing", "courses": ["Big Data Foundations"], "projects": ["Build a-Mini Warehouse"]},
            {"skill": "AWS", "courses": ["AWS S3 & Redshift Basics"], "projects": ["Cloud Data Pipeline"]}
        ]
    }


def predict_career_path():
    """[FAKE] Predicts probable next roles."""
    print("--- 🎬 FAKE calling predict_career_path ---")

    return {
        "status": "success",
        "predictions": [
            {"next_role": "Senior Data Engineer", "frequency": 50},
            {"next_role": "Analytics Engineer", "frequency": 35},
            {"next_role": "ML Engineer", "frequency": 20}
        ]
    }


def find_collaborator(skills: list, branch: str = None):
    """[FAKE] Finds users with complementary or similar skills."""
    print("--- 🎬 FAKE calling find_collaborator ---")

    return {
        "status": "success",
        "matches": [
            {"name": "Priya Sharma", "branch": "Computer Science", "similarity": 0.91},
            {"name": "Rohan Gupta", "branch": "Information Technology", "similarity": 0.88},
            {"name": "Aisha Khan", "branch": "Computer Science", "similarity": 0.85}
        ]
    }


# === Model and Tool Configuration ===
# This list tells the AI what functions it is allowed to call.
# It MUST match the fake functions we defined above.
tools = [
    genai.protos.Tool(
        function_declarations=[
            genai.protos.FunctionDeclaration(
                name="analyze_skill_gap",
                description="Use this when a user wants to know what skills they are missing for a new job.",
                parameters=genai.protos.Schema(
                    type=genai.protos.Type.OBJECT,
                    properties={
                        "target_role": genai.protos.Schema(type=genai.protos.Type.STRING, description="The job title")
                    },
                    required=["target_role"]
                )
            ),
            genai.protos.FunctionDeclaration(
                name="optimize_learning_path",
                description="Use this when a user has a list of missing skills and wants a plan to learn them.",
                parameters=genai.protos.Schema(
                    type=genai.protos.Type.OBJECT,
                    properties={
                        "missing_skills": genai.protos.Schema(
                            type=genai.protos.Type.ARRAY,
                            items=genai.protos.Schema(type=genai.protos.Type.STRING)
                        )
                    },
                    required=["missing_skills"]
                )
            ),
            genai.protos.FunctionDeclaration(
                name="predict_career_path",
                description="Predicts the user's next likely career steps based on their current role.",
                parameters=genai.protos.Schema(type=genai.protos.Type.OBJECT, properties={})  # No args needed
            ),
            genai.protos.FunctionDeclaration(
                name="find_collaborator",
                description="Finds other people (collaborators) based on a list of skills or academic branch.",
                parameters=genai.protos.Schema(
                    type=genai.protos.Type.OBJECT,
                    properties={
                        "skills": genai.protos.Schema(
                            type=genai.protos.Type.ARRAY,
                            items=genai.protos.Schema(type=genai.protos.Type.STRING)
                        ),
                        "branch": genai.protos.Schema(type=genai.protos.Type.STRING,
                                                      description="e.g., Computer Science")
                    },
                    required=["skills"]  # Made skills required for a good demo
                )
            ),
        ]
    )
]

# Store your FAKE functions in a dictionary
available_functions = {
    "analyze_skill_gap": analyze_skill_gap,
    "optimize_learning_path": optimize_learning_path,
    "predict_career_path": predict_career_path,
    "find_collaborator": find_collaborator,
}

# Initialize the model with the tools
model = genai.GenerativeModel('gemini-2.0-flash', tools=tools)
chat = model.start_chat(history=[])

print("✅ Chatbot initialized. (Hollywood Mode 🎬)")
print("Type 'exit' to quit.")

# === Main Chat Loop ===
while True:
    prompt = input("\nUser: ")
    if prompt.lower() == "exit":
        break

    try:
        response = chat.send_message(prompt)

        if response.parts[0].function_call:
            function_call = response.parts[0].function_call
            function_name = function_call.name

            if function_name in available_functions:
                function_to_call = available_functions[function_name]
                function_args = {key: value for key, value in function_call.args.items()}

                print(f"--- 🤖 AI calling {function_name}({function_args}) ---")

                # Call the FAKE function
                function_response = function_to_call(**function_args)

                print(f"--- 📊 Function returned: {function_response} ---")

                # Send the function's result back to the model
                response = chat.send_message(
                    genai.protos.Part(
                        function_response={"name": function_name, "response": function_response}
                    )
                )

            print(f"AI: {response.text}")

        else:
            print(f"AI: {response.text}")

    except Exception as e:
        print(f"An error occurred: {e}")

print("\nChat session ended.")