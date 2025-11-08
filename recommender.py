# recommender.py
import torch
import pandas as pd
import torch.nn.functional as F
from neo4j import GraphDatabase


class CareerGraphRecommender:
    def __init__(self, neo4j_driver, node_csv, edge_csv, embedding_file):
        print("🚀 Initializing CareerGraphRecommender...")
        self.driver = neo4j_driver

        # Load GNN assets
        try:
            self.embeddings = torch.load(embedding_file, weights_only=False)
        except Exception as e:
            print(f"Error loading embeddings with weights_only=False: {e}")
            print("Attempting to load with default settings...")
            self.embeddings = torch.load(embedding_file)  # Fallback

        self.node_df = pd.read_csv(node_csv)
        self.edge_df = pd.read_csv(edge_csv)

        # Create the critical 'id' to 'tensor index' mapping
        self.id2idx = {node_id: i for i, node_id in enumerate(self.node_df["id:ID"])}

        print("✅ Recommender is ready.")

    def find_similar_people(self, skills: list = None, branch: str = None, top_k: int = 5):
        """
        Finds similar people using GNN embeddings based on skills or branch.
        This is the REAL implementation of your "Matchmaker / find_collaborator".
        """
        print(f"--- 💡 GNN calling find_similar_people for skills: {skills}, branch: {branch} ---")

        candidates_mask = self.node_df[":LABEL"] == "Person"
        if branch:
            candidates_mask &= self.node_df["branch"].str.contains(branch, case=False, na=False)

        candidate_indices = self.node_df[candidates_mask].index.tolist()
        if not candidate_indices:
            return {"status": "error", "message": "No candidates found."}

        if skills:
            people_with_skills = set()
            for skill in skills:
                skill_match = self.node_df[(self.node_df[":LABEL"] == "Skill") &
                                           (self.node_df["name"].str.contains(skill, case=False, na=False))]

                if len(skill_match) > 0:
                    skill_id = skill_match.iloc[0]["id:ID"]
                    edges = self.edge_df[(self.edge_df[":END_ID"] == skill_id) &
                                         (self.edge_df[":TYPE"] == "LEARNED")]

                    for person_id in edges[":START_ID"]:
                        person_idx = self.id2idx.get(person_id)
                        if person_idx in candidate_indices:
                            people_with_skills.add(person_idx)

            if people_with_skills:
                candidate_indices = list(people_with_skills)
            else:
                return {"status": "error", "message": "No candidates found with those skills."}

        candidate_embeddings = self.embeddings[candidate_indices]
        query_embedding = candidate_embeddings.mean(dim=0, keepdim=True)
        similarities = F.cosine_similarity(query_embedding, candidate_embeddings)

        top_indices = similarities.argsort(descending=True)[:top_k]

        results = []
        for idx in top_indices:
            person_idx = candidate_indices[idx.item()]
            person_data = self.node_df.iloc[person_idx]
            results.append({
                "name": person_data["name"],
                "branch": person_data["branch"],
                "similarity": similarities[idx].item()
            })

        return {"status": "success", "matches": results}

    # ==================================================================
    # === MODIFIED FUNCTION ===
    # ==================================================================
    def analyze_skill_gap(self, user_skills: list, target_role: str):
        """
        [MODIFIED] Compares user's skills against a target role's requirements.
        Workaround: Infers required skills by finding skills commonly
        held by people who have that role.
        """
        print(f"--- 💡 Neo4j calling analyze_skill_gap for role: {target_role} (WORKAROUND_QUERY)---")

        # This query finds people with the target role,
        # finds the skills they LEARNED, and counts the frequency.
        # It returns the most common skills as the "required" ones.
        query = """
        MATCH (p:Person)-[:HAS_ROLE]->(r:Role {name: $role_name})
        MATCH (p)-[:LEARNED]->(s:Skill)
        WITH s, count(p) AS skill_frequency
        ORDER BY skill_frequency DESC
        RETURN collect(s.name) as required_skills
        """

        with self.driver.session() as session:
            result = session.run(query, role_name=target_role)
            data = result.single()

            # Check if the query returned any skills at all
            if not data or not data['required_skills']:
                return {"status": "error",
                        "message": f"Role '{target_role}' not found or no skills could be inferred for it."}

            # Use all inferred skills. You could also take top_k (e.g., required_skills = set(data['required_skills'][:10]))
            required_skills = set(data['required_skills'])
            user_skills_set = set(user_skills)

            missing_skills = list(required_skills - user_skills_set)
            existing_skills = list(required_skills & user_skills_set)

            return {
                "status": "success",
                "target_role": target_role,
                "missing_skills": missing_skills,
                "existing_skills": existing_skills,
                "note": "Skills were inferred from common profiles, not from a direct 'REQUIRES' link."
            }

    def optimize_learning_path(self, missing_skills: list):
        """
        Finds courses and projects related to a list of missing skills
        by querying the LIVE Neo4j graph.
        """
        print(f"--- 💡 Neo4j calling optimize_learning_path for skills: {missing_skills} ---")

        # This query assumes (Course)-[:TEACHES]->(Skill) and (Skill)-[:USED_IN]->(Project)
        # Your old data screenshot showed USED_IN, so this *should* work.
        query = """
        UNWIND $skills AS skill_name
        MATCH (s:Skill {name: skill_name})

        // Find courses that teach this skill
        OPTIONAL MATCH (c:Course)-[:TEACHES]->(s)

        // Find projects that use this skill (Skill-USED_IN->Project)
        OPTIONAL MATCH (s)-[:USED_IN]->(p:Project) 

        RETURN s.name as skill, 
               collect(DISTINCT c.name) as courses, 
               collect(DISTINCT p.name) as projects
        """

        with self.driver.session() as session:
            result = session.run(query, skills=missing_skills)
            path = [dict(record) for record in result]

            # Check if any results were returned
            if not path or all(not d['courses'] and not d['projects'] for d in path):
                return {"status": "error", "message": "Could not find any courses or projects for those skills."}

            return {"status": "success", "learning_path": path}

    def predict_career_path(self, current_role: str):
        """
        Finds the most common next roles for people who
        also have the user's current role.
        """
        print(f"--- 💡 Neo4j calling predict_career_path for role: {current_role} ---")

        query = """
        MATCH (p:Person)-[:HAS_ROLE]->(r1:Role {name: $current_role})
        MATCH (p)-[:HAS_ROLE]->(r2:Role)
        WHERE r1 <> r2
        RETURN r2.name as next_role, count(p) AS frequency
        ORDER BY frequency DESC
        LIMIT 5
        """
        with self.driver.session() as session:
            result = session.run(query, current_role=current_role)
            predictions = [dict(record) for record in result]

            if not predictions:
                return {"status": "error", "message": f"Could not predict next roles for '{current_role}'."}

            return {"status": "success", "predictions": predictions}