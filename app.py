import streamlit as st        
import requests                 
import time                     
import os                       
from io import BytesIO          

from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet

from dotenv import load_dotenv
load_dotenv()
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Local RAG Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Local RAG Assistant")
st.caption("Streamlit + FastAPI + Local RAG")

with st.sidebar:
    st.header("⚙️ Settings")

    strategy = st.selectbox(
        "Retrieval Strategy",
        [
            "dense",
            "sparse",
            "hybrid",
            "expanded",
            "selfquery",
            "reranked",
            "multihop"
        ]
    )

    top_k = st.slider("Top-K Contexts", 1, 4, 2)

question = st.text_input(
    "Ask a question from your documents",
    placeholder="Example: What is artificial intelligence?"
)

if st.button("Response", use_container_width=True) and question.strip():

    with st.spinner("Thinking..."):

        t0 = time.time()

        resp = requests.post(
            f"{API_URL}/ask",
            json={
                "question": question,
                "strategy": strategy,
                "top_k": top_k
            },
            timeout=180
        )

        t1 = time.time()

    if resp.status_code == 200:
        data = resp.json()

        c1, c2, c3 = st.columns(3)
        c1.metric("Strategy", data["strategy"])
        c2.metric("Retrieval Time", f"{data['retrieval_time']:.2f}s")
        c3.metric("Generation Time", f"{data['generation_time']:.2f}s")
        st.subheader("📝 Answer")
        st.write(data["answer"])

        st.subheader("📄 Sources (Filenames)")
        for i, src in enumerate(data["sources"], 1):
            st.write(f"[{i}] {src}")

        st.caption(f"⏱ Total Roundtrip: {(t1 - t0):.2f}s")

        def create_pdf(question, answer, sources):
            """
            Creates a PDF file in memory containing:
            - Question
            - Answer
            - Source filenames
            """
            buffer = BytesIO()
            doc = SimpleDocTemplate(buffer, pagesize=A4)
            styles = getSampleStyleSheet()

            content = [
                Paragraph("<b>Question</b>: " + question, styles["Normal"]),
                Paragraph("<br/><b>Answer</b>:<br/>" +
                          answer, styles["Normal"]),
                Paragraph("<br/><b>Sources</b>:", styles["Normal"])
            ]

            for s in sources:
                content.append(Paragraph("- " + s, styles["Normal"]))

            doc.build(content)
            buffer.seek(0)
            return buffer

        pdf = create_pdf(
            question,
            data["answer"],
            data["sources"]
        )

    
        st.download_button(
            "📥 Download Answer as PDF",
            data=pdf,
            file_name="rag_answer.pdf",
            mime="application/pdf",
            use_container_width=True
        )
    else:
        st.error(f"API Error: {resp.status_code}\n{resp.text}")
