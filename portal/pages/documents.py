from pathlib import Path

import httpx
import streamlit as st

from portal.auth import get_backend_url, render_auth


MAX_DOCUMENT_SIZE = 5 * 1024 * 1024
ALLOWED_TYPES = ["pdf", "txt", "md"]


st.title("Document Management")
st.caption("Upload and configure access for HR documents.")

backend_url = get_backend_url()
if not backend_url:
    st.info("Set the COMPANY_AI_API_URL environment variable before managing documents.")

if not render_auth(backend_url):
    st.info("Sign in to manage documents.")
    st.stop()

auth_user = st.session_state.get("auth_user")
if not isinstance(auth_user, dict) or auth_user.get("role") != "hr":
    st.error("403 Forbidden")
    st.caption("Only HR users can manage documents.")
    st.stop()

access_token = st.session_state["access_token"]
headers = {"Authorization": f"Bearer {access_token}"}

with st.container(border=True):
    st.subheader("Upload a document")
    uploaded_file = st.file_uploader(
        "Drag and drop or browse",
        type=ALLOWED_TYPES,
        accept_multiple_files=False,
    )
    allowed_roles = st.multiselect(
        "Roles that can see this document",
        options=["employee", "manager", "hr"],
        default=["employee", "manager", "hr"],
    )

    if st.button("Upload document", type="primary"):
        if uploaded_file is None:
            st.error("Choose a file to upload.")
        elif (
            uploaded_file.name
            and Path(uploaded_file.name).suffix.lower().lstrip(".") not in ALLOWED_TYPES
        ):
            st.error("Unsupported file type. Allowed types are PDF, TXT, and MD.")
        elif len(uploaded_file.getvalue()) > MAX_DOCUMENT_SIZE:
            st.error("File is too large. Maximum size is 5 MB.")
        elif not allowed_roles:
            st.error("Select at least one role.")
        else:
            try:
                response = httpx.post(
                    f"{backend_url}/documents",
                    headers=headers,
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type,
                        )
                    },
                    data={"allowed_roles": allowed_roles},
                    timeout=30.0,
                )
                response.raise_for_status()
                st.success(f"Uploaded {uploaded_file.name}")
                st.rerun()
            except httpx.HTTPStatusError as error:
                try:
                    detail = error.response.json().get("detail")
                except (ValueError, AttributeError):
                    detail = None
                st.error(detail or f"The upload failed (HTTP {error.response.status_code}).")
            except httpx.RequestError:
                st.error("Could not reach the backend. Please try again.")

st.subheader("Uploaded documents")
try:
    response = httpx.get(
        f"{backend_url}/documents",
        headers=headers,
        timeout=10.0,
    )
    response.raise_for_status()
    documents = response.json()
except httpx.HTTPStatusError as error:
    st.error(f"Could not load documents (HTTP {error.response.status_code}).")
except httpx.RequestError:
    st.error("Could not reach the backend.")
except (ValueError, TypeError):
    st.error("The backend returned an unexpected document response.")
else:
    if not isinstance(documents, list) or not documents:
        st.info("No documents uploaded yet.")
    else:
        rows = []
        for document in documents:
            if not isinstance(document, dict):
                continue
            size = document.get("size", 0)
            rows.append(
                {
                    "Name": document.get("name", ""),
                    "Size": f"{int(size) / 1024:.1f} KB" if isinstance(size, int) else str(size),
                    "Date": document.get("date", document.get("uploaded_at", "")),
                    "Allowed roles": ", ".join(document.get("allowed_roles", [])),
                }
            )
        st.dataframe(rows, use_container_width=True, hide_index=True)
