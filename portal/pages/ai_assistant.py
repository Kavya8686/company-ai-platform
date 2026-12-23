import json

import httpx
import streamlit as st

from portal.auth import get_backend_url, render_auth

CHAT_REQUEST_TIMEOUT = httpx.Timeout(
    connect=5.0,
    read=160.0,
    write=10.0,
    pool=5.0,
)


def request_answer(
    message: str,
    backend_url: str,
    access_token: str,
) -> tuple[str, list[str]]:
    response = httpx.post(
        f"{backend_url}/chat",
        json={"message": message},
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=CHAT_REQUEST_TIMEOUT,
    )
    response.raise_for_status()

    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("answer"), str):
        raise ValueError("The backend response did not contain an answer.")

    sources = payload.get("sources", [])
    if not isinstance(sources, list) or not all(isinstance(source, str) for source in sources):
        raise ValueError("The backend response contained invalid sources.")

    return payload["answer"], sources


def render_message(message: dict[str, object]) -> None:
    role = str(message["role"])
    with st.chat_message(role):
        if message.get("error"):
            st.error(str(message["content"]))
            return

        st.markdown(str(message["content"]))
        if role == "assistant":
            sources = message.get("sources", [])
            source_list = sources if isinstance(sources, list) else []
            st.caption(
                "Sources: " + (", ".join(str(source) for source in source_list) or "None returned")
            )


st.title("AI Assistant")
st.caption("Ask questions about the fictional company HR documents.")

backend_url = get_backend_url()
if not backend_url:
    st.info("Set the COMPANY_AI_API_URL environment variable before using chat.")

if not render_auth(backend_url):
    st.info("Sign in to use the assistant.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for chat_message in st.session_state.messages:
    render_message(chat_message)

prompt = st.chat_input("Ask a question")
if prompt:
    user_message: dict[str, object] = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_message)
    render_message(user_message)

    with st.chat_message("assistant"):
        if not backend_url:
            error_message = (
                "The assistant isn't configured yet. Set COMPANY_AI_API_URL and restart the portal."
            )
            st.error(error_message)
            st.session_state.messages.append(
                {"role": "assistant", "content": error_message, "error": True}
            )
        else:
            try:
                with st.spinner("Finding an answer..."):
                    answer, sources = request_answer(
                        prompt,
                        backend_url,
                        st.session_state["access_token"],
                    )
            except httpx.HTTPStatusError as error:
                if error.response.status_code == 401:
                    st.session_state.pop("access_token", None)
                    st.session_state.pop("auth_user", None)
                    st.session_state.pop("messages", None)
                    st.error("Your session expired. Please sign in again.")
                    st.rerun()
                error_message = (
                    f"The backend returned an error (HTTP {error.response.status_code}). "
                    "Please try again shortly."
                )
                st.error(error_message)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_message, "error": True}
                )
            except httpx.ConnectTimeout:
                error_message = (
                    "The backend connection timed out. Check that the backend is running "
                    "and try again."
                )
                st.error(error_message)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_message, "error": True}
                )
            except httpx.TimeoutException:
                error_message = (
                    "The assistant is taking longer than expected. Please wait a moment "
                    "before retrying."
                )
                st.error(error_message)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_message, "error": True}
                )
            except httpx.ConnectError:
                error_message = (
                    "I can't reach the backend. Check COMPANY_AI_API_URL and confirm "
                    "the backend is running."
                )
                st.error(error_message)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_message, "error": True}
                )
            except httpx.RequestError:
                error_message = "A network error interrupted the chat request. Please try again."
                st.error(error_message)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_message, "error": True}
                )
            except (json.JSONDecodeError, ValueError):
                error_message = (
                    "The assistant received an unexpected response. Please try again shortly."
                )
                st.error(error_message)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_message, "error": True}
                )
            else:
                assistant_message: dict[str, object] = {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                }
                st.markdown(answer)
                st.caption("Sources: " + (", ".join(sources) or "None returned"))
                st.session_state.messages.append(assistant_message)
