import json
from urllib.error import URLError
from urllib.request import urlopen

import streamlit as st

st.set_page_config(page_title="Company AI Assistant")
st.title("Company AI Assistant")
st.caption("HR assistant portal · fictional company data only")

backend_url = st.text_input("Backend URL", value="http://127.0.0.1:8000")

if st.button("Check backend health"):
    health_url = f"{backend_url.rstrip('/')}/health"
    try:
        with urlopen(health_url, timeout=5) as response:
            health = json.load(response)
    except (URLError, TimeoutError, json.JSONDecodeError) as error:
        st.error(f"Could not read backend health: {error}")
    else:
        st.success(f"Backend status: {health.get('status', 'unknown')}")
