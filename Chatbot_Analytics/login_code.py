import os
import json
from flask import Flask, request, jsonify
from pathlib import Path

app = Flask(__name__)

ANALYTICS_DIR = "/storage"
DATA_FILE = ANALYTICS_DIR + "/database/user_db.json"

def ensure_datafile():
    """
    Ensure that the user database file exists and is initialized.

    - Creates parent directories if they do not exist
    - Initializes the JSON file with default structure if missing or empty

    Default JSON structure:
    {
        "users": [],
        "plants": [],
        "databases": [],
        "plant_response": {}
    }
    """

    if not os.path.exists(DATA_FILE) or os.path.getsize(DATA_FILE) == 0:
        os.makedirs(os.path.dirname(DATA_FILE), exist_ok=True)
        with open(DATA_FILE, "w") as f:
            json.dump(
                {
                    "users": [],
                    "plants": [],
                    "databases": [],
                    "plant_response": {}
                },
                f,
                indent=4
            )

def load_data():

    """
    Load and return the contents of the user database JSON file.

    - Ensures the file exists before reading
    - Handles file read/parsing errors gracefully

    Returns:
        dict | None: Parsed JSON data or None if an error occurs
    """
    ensure_datafile()
    try:
        with open(DATA_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return None

def fetch_by_user_name():

    """
    Fetch plant details for a user using a strict username + email match.

    Validation rules:
    - Both username and email must be provided
    - Username AND email must match the same user record
    - Only plants mapped to the user are returned

    Request Payload (JSON or form-data):
        {
            "user_name": "<username>",
            "user_email": "<email>"
        }

    Returns:
        Flask Response:
            - 200: Success with plant details
            - 400: Missing username/email
            - 401: User not found or mismatch
            - 404: No plants mapped to the user
            - 500: Internal error while loading data
    """

    data = load_data()
    if not data:
        return jsonify({"status": "failure", "data": []}), 500

    payload = request.json if request.is_json else request.form

    user_name = payload.get("user_name")
    email_id = payload.get("user_email")

    if not user_name or not email_id:
        return jsonify({
            "status": "failure",
            "plant_id": []
        }), 400

    user_name = user_name.strip().lower()
    email_id = email_id.strip().lower()

    user = next(
        (
            u for u in data.get("users", [])
            if u.get("user_name", "").lower() == user_name
            and u.get("email_id", "").lower() == email_id
        ),
        None
    )

    if not user:
        return jsonify({
            "status": "failure",
            "plant_id": []
        }), 401

    plant_ids = []
    plant_names = []

    for pid in user.get("plant_id", []):
        plant = next(
            (p for p in data.get("plants", []) if p.get("plant_id") == pid),
            None
        )
        if plant:
            plant_ids.append(plant["plant_id"])
            plant_names.append(plant["plant_name"])

    if not plant_ids:
        return jsonify({
            "status": "failure",
            "plant_details": [{"plant_id": i, "plant_name": n} for i, n in zip(plant_ids, plant_names)]

        }), 404

    return jsonify({
        "status": "success",
        "plant_details": [{"plant_id": i, "plant_name": n} for i, n in zip(plant_ids, plant_names)]

    }), 200

def get_db_by_plant_id(plant_id):
    """
    Retrieve database details associated with a given plant ID.

    Lookup flow:
    - Find plant using plant_id
    - Extract database_id from plant
    - Find matching database entry

    Args:
        plant_id (str | int): Unique plant identifier

    Returns:
        dict | None:
            {
                "database_name": "<name>",
                "database_location": "<location>"
            }
            or None if plant/database not found
    """

    data = load_data()
    if not data:
        return None

    search_id = str(plant_id).strip()

    plant = next(
        (p for p in data.get("plants", [])
         if str(p.get("plant_id", "")).strip() == search_id),
        None
    )
    if not plant:
        return None

    db_search_id = str(plant.get("database_id", "")).strip()

    db = next(
        (d for d in data.get("databases", [])
         if str(d.get("database_id")) == str(plant.get("database_id"))),
        None
    )
    print(db)

    if not db:
        return None

    return {
        "database_name": db.get("database_name"),
        "database_location": db.get("database_location")
    }
def validate_multi_plant_compare(payload=None):
    """
    Validates user credentials and plant access rights.

    Args:
        payload (dict, optional): Contains 'user_name', 'user_email',
                                  'default_plant_id', 'selected_plant_ids'.
                                  If None, falls back to request.json / request.form.

    Returns:
        tuple: (Flask Response object, HTTP status code)
    """
    if payload is None:
        payload = request.json if request.is_json else request.form

    data = load_data()
    if not data:
        return jsonify({"status": "failure", "message": "Database error"}), 500

    user_name   = payload.get("user_name")
    email_id    = payload.get("user_email")
    default_pid = payload.get("default_plant_id")
    requested_list = payload.get("selected_plant_ids", [])

    if not user_name or not email_id:
        return jsonify({
            "status": "failure",
            "message": "user_name and user_email are required"
        }), 400

    user_name = user_name.strip().lower()
    email_id  = email_id.strip().lower()

    user = next(
        (u for u in data.get("users", [])
         if u.get("user_name", "").lower() == user_name
         and u.get("email_id", "").lower() == email_id),
        None
    )
    if not user:
        return jsonify({"status": "failure", "message": "User not found"}), 401

    allowed_plants = [str(p) for p in user.get("plant_id", [])]

    def get_plant_name(pid):
        pid_str = str(pid)
        plant = next(
            (p for p in data.get("plants", []) if str(p.get("plant_id")) == pid_str),
            None
        )
        return plant.get("plant_name") if plant else "Unknown Plant"

    if requested_list:
        plant_ids = [str(p).strip() for p in requested_list if p]
        invalid = [pid for pid in plant_ids if pid not in allowed_plants]
        if invalid:
            return jsonify({
                "status": "failure",
                "message": f"Access denied for these plants: {invalid}"
            }), 403

        plant_list = [
            {
                "plant_id": pid,
                "plant_name": get_plant_name(pid)
            }
            for pid in plant_ids
        ]
    else:
        plant_list = [
            {
                "plant_id": pid,
                "plant_name": get_plant_name(pid)
            }
            for pid in allowed_plants
        ]

    default_pid_str = None
    default_plant_name = None
    if default_pid is not None:
        default_pid_str = str(default_pid).strip()
        if default_pid_str not in allowed_plants:
            return jsonify({
                "status": "failure",
                "message": f"Default plant {default_pid_str} is not assigned to this user"
            }), 403
        default_plant_name = get_plant_name(default_pid_str)

    plant_databases = {}
    for item in plant_list:
        pid = item["plant_id"]
        db_info = get_db_by_plant_id(pid)
        if not db_info:
            return jsonify({
                "status": "failure",
                "message": f"Database mapping not found for plant {pid}"
            }), 404
        plant_databases[pid] = db_info

    response = {
        "status": "success",
        "plant_databases": plant_databases,
        "plant_list": plant_list,
        "message": "Multiple plant access validated"
    }

    if default_pid_str:
        response["default_plant_id"] = default_pid_str
        response["default_plant_name"] = default_plant_name

    return jsonify(response), 200