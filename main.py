import os
import sqlite3

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader


load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

MODEL = os.getenv("OPENAI_MODEL", "gpt-5.5")

app = FastAPI(title="AI Document Intelligence System")



os.makedirs("uploads", exist_ok=True)


def get_db():

    return sqlite3.connect("documents.db")


def create_database():

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            content TEXT
        )
    """)

    conn.commit()
    conn.close()


create_database()


class QuestionRequest(BaseModel):

    document_id: int
    question: str


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".pdf"):

        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed"
        )

    content = await file.read()

    if not content.startswith(b"%PDF-"):

        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file"
        )

    file_path = os.path.join("uploads", file.filename)

    try:

        with open(file_path, "wb") as f:
            f.write(content)

        reader = PdfReader(file_path)

        text = ""

        for page in reader.pages:

            text += page.extract_text() or ""

        if not text.strip():

            raise HTTPException(
                status_code=400,
                detail="No readable text found in PDF"
            )

        conn = get_db()
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO documents (filename, content)
            VALUES (?, ?)
        """, (file.filename, text))

        document_id = cursor.lastrowid

        conn.commit()
        conn.close()

        return {
            "message": "Document uploaded successfully",
            "document_id": document_id,
            "filename": file.filename
        }

    except HTTPException:
        raise

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Unable to process PDF"
        )

    finally:

        if os.path.exists(file_path):
            os.remove(file_path)


def get_document(document_id):

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT filename, content
        FROM documents
        WHERE id = ?
    """, (document_id,))

    document = cursor.fetchone()

    conn.close()

    return document


@app.post("/ask")
def ask_question(request: QuestionRequest):

    document = get_document(request.document_id)

    if not document:

        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    filename, content = document

    try:

        response = client.responses.create(

            model=MODEL,

            instructions="""
            You are an AI Document Intelligence Assistant.

            Answer questions using only the provided document.

            Rules:
            1. Give clear and simple answers.
            2. Never invent information.
            3. If information is missing, say so.
            4. Keep answers relevant to the question.
            """,

            input=f"""
            Document Name: {filename}

            Document Content:
            {content[:50000]}

            Question:
            {request.question}
            """
        )

        return {
            "document": filename,
            "question": request.question,
            "answer": response.output_text
        }

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="AI question processing failed"
        )


@app.get("/summarize/{document_id}")
def summarize_document(document_id: int):

    document = get_document(document_id)

    if not document:

        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    filename, content = document

    try:

        response = client.responses.create(

            model=MODEL,

            instructions="""
            You are a document summarization assistant.

            Create a summary containing:
            1. Main topic
            2. Important points
            3. Key information
            4. Final summary

            Do not invent information.
            """,

            input=f"""
            Document: {filename}

            Content:
            {content[:50000]}
            """
        )

        return {
            "document": filename,
            "summary": response.output_text
        }

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Document summarization failed"
        )


@app.get("/documents")
def list_documents():

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, filename
        FROM documents
        ORDER BY id DESC
    """)

    documents = cursor.fetchall()

    conn.close()

    return {
        "total_documents": len(documents),
        "documents": documents
    }


# HOME
@app.get("/")
def home():

    return {
        "message": "AI Document Intelligence System is running"
    }