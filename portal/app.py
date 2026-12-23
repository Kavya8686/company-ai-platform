import json
from urllib.error import URLError
from urllib.request import urlopen

import streamlit as st

from portal.auth import get_backend_url, render_auth

st.set_page_config(page_title="Company AI Assistant")
st.title("Company AI Assistant")
st.caption("HR assistant portal · fictional company data only")

backend_url = get_backend_url()
render_auth(backend_url)

if not backend_url:
    st.info("Set COMPANY_AI_API_URL before using the portal.")
elif st.button("Check backend health"):
    health_url = f"{backend_url}/health"
    try:
        with urlopen(health_url, timeout=5) as response:
            health = json.load(response)
    except (URLError, TimeoutError, json.JSONDecodeError) as error:
        st.error(f"Could not read backend health: {error}")
    else:
        st.success(f"Backend status: {health.get('status', 'unknown')}")
