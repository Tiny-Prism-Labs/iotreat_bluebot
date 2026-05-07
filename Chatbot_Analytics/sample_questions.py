import json
import os
from flask import jsonify
from pathlib import Path

# PROJECT_ROOT = Path(__file__).resolve().parents[1]
# ANALYTICS_DIR = PROJECT_ROOT / "Chatbot_Analytics"
ANALYTICS_DIR = "/storage"
DATA_FILE = ANALYTICS_DIR +"/database/sample_questions.json"


# ----------------------------------------
# Load JSON safely
# ----------------------------------------
def load_data():
    if not os.path.exists(DATA_FILE):
        return None

    try:
        with open(DATA_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return None


# ----------------------------------------
# Fetch questions for a plant
# ----------------------------------------
def get_questions_by_plant_id(data, plant_id):
    if not data or "plants" not in data:
        return None

    for plant in data["plants"]:
        if plant.get("plant_id") == plant_id:
            questions = plant.get("plant_id_specific")
            if isinstance(questions, list) and questions:
                return questions

    return None


# ----------------------------------------
# API Logic
# ----------------------------------------
def sample_questions_details(plant_id):
    try:
        # Validate plant_id
        if not isinstance(plant_id, int):
            return jsonify({"status": "failure", "data": []})

        data = load_data()
        if not data:
            return jsonify({"status": "failure", "data": []})

        questions = get_questions_by_plant_id(data, plant_id)
        if not questions:
            return jsonify({"status": "failure", "data": []})

        return jsonify({
            "status": "success",
            "data": questions
        })

    except Exception:
        return jsonify({
            "status": "failure",
            "data": []
        })
