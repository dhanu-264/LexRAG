"""Streamlit front end for LexRAG."""
import json
import os

import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
NOT_FOUND = "I couldn't find this in the RBI circulars I have indexed."

st.set_page_config(page_title="LexRAG", page_icon="⚖️")
st.title("LexRAG")
st.caption("Cited answers from RBI Master Directions. Not legal advice.")

question = st.text_area("Your question", max_chars=1000, height=100)
mode = st.selectbox("Retrieval mode (for demos)", ["hybrid_rerank", "hybrid", "vector"])
use_dates = st.checkbox("Filter by issue date")
filters = None
if use_dates:
    left, right = st.columns(2)
    start, end = left.date_input("From", value=None), right.date_input("To", value=None)
    filters = {"date_from": start.isoformat() if start else None, "date_to": end.isoformat() if end else None}

if st.button("Ask", type="primary") and question.strip():
    box, final = st.empty(), None
    text = ""
    try:
        with requests.post(f"{API}/ask/stream", json={"question": question, "filters": filters, "mode": mode},
                           stream=True, timeout=120) as resp:
            if resp.status_code != 200:
                st.error(resp.json().get("detail", "Request failed") if resp.headers.get(
                    "content-type", "").startswith("application/json") else "Request failed")
            else:
                for line in resp.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data: "):
                        continue
                    data = json.loads(line[6:])
                    if "delta" in data:
                        text += data["delta"]
                        box.markdown(text + "▌")
                    elif "error" in data:
                        st.error(data["error"])
                    elif data.get("done"):
                        final = data
    except requests.RequestException:
        st.error("Cannot reach the LexRAG API.")
    if final:
        if final["found"]:
            box.markdown(final["answer"])
        else:
            box.empty()
            st.info(NOT_FOUND)
        for s in final["sources"]:
            with st.expander(f"{s['circular_no']}, p.{s['page']}: {s['title']}"):
                st.write(s["snippet"])
                st.markdown(f"[Open the PDF or page]({s['url']})")
        st.caption(f"Latency: {final['latency_ms']} ms")
