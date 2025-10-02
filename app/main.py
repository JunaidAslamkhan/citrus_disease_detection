from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse, FileResponse
import os

from starlette.staticfiles import StaticFiles

from model import predict_image
import psycopg2
from psycopg2.extras import RealDictCursor
from passlib.context import CryptContext



import os
from fastapi import FastAPI
from starlette.staticfiles import StaticFiles

app = FastAPI()

# Get BASE_DIR = D:\citrus_disease\app
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# This will give D:\citrus_disease\app\static
STATIC_DIR = os.path.join(BASE_DIR, "static")

# Mount /static if folder exists
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    print(f"✅ Static directory mounted at: {STATIC_DIR}")
else:
    print(f"⚠️ Static folder not found at {STATIC_DIR}. Skipping static mounting.")











app = FastAPI(title="Plant Disease Classifier")

# Define base directory (folder where main.py lives)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Construct absolute path for static folder
STATIC_DIR = os.path.join(BASE_DIR, "static")

# Mount static files only if folder exists
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    print(f"✅ Static directory mounted at: {STATIC_DIR}")
else:
    print(f"⚠️ Static folder not found at {STATIC_DIR}. Skipping static mounting.")



pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

DB_CONFIG = {
    "dbname": "citrus_disease",
    "user": "postgres",
    "password": "747066",
    "host": "localhost",
    "port": 5432
}


# ------------------ Helper DB Functions ------------------
def get_connection():
    return psycopg2.connect(**DB_CONFIG, cursor_factory=RealDictCursor)


# ------------------ Routes ------------------ #
@app.get("/")
async def home():
    """Serve the index HTML page."""
    # Use absolute path to your template
    return FileResponse(r"D:\citrus_disease\templates\index.html")


@app.post("/predict")
async def predict_disease(file: UploadFile = File(...)):
    """Handles image upload and ML prediction."""
    try:
        if not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Only image files are allowed.")

        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        with open(file_path, "wb") as buffer:
            buffer.write(await file.read())

        print(f"✅ File saved: {file_path}")

        prediction_result = predict_image(file_path)
        print(f"🔍 Prediction from model: {prediction_result}")

        os.remove(file_path)
        print(f"🗑️ File deleted: {file_path}")

        return JSONResponse(content={
            "filename": file.filename,
            "label": prediction_result["label"],
            "confidence": prediction_result["confidence"]
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/solution")
async def get_solution(label: str = Query(..., description="Disease label to search in DB")):
    """
    Fetch only the treatment text from DB where the name matches the given label.
    Strips 'Citrus ' prefix and ignores case.
    """
    try:
        clean_label = label.strip()
        if clean_label.lower().startswith("citrus "):
            clean_label = clean_label[7:].strip()

        print("🔍 Received label from frontend:", label)
        print("🔍 Cleaned label for DB search:", clean_label)

        conn = get_connection()
        cur = conn.cursor()

        query = "SELECT treatment FROM treatments WHERE LOWER(name) = LOWER(%s)"
        print("🔍 SQL Query:", query)

        cur.execute(query, (clean_label,))
        result = cur.fetchone()

        print("🔍 DB Result:", result)

        cur.close()
        conn.close()

        if not result:
            raise HTTPException(status_code=404, detail=f"No treatment found for label '{label}'")

        return JSONResponse(content={"treatment": result["treatment"]})

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ------------------ Run Server ------------------ #
if __name__ == "__main__":
    import uvicorn

    print("🚀 Server running at http://127.0.0.1:8000")
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
