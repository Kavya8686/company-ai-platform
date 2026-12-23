import json
import os

import httpx
import streamlit as st


def get_backend_url() -> str:
    return os.getenv("COMPANY_AI_API_URL", "").strip().rstrip("/")


def _store_login(payload: object) -> bool:
    if not isinstance(payload, dict):
        return False
    token = payload.get("access_token")
    user = payload.get("user")
    if (
        not isinstance(token, str)
        or not token
        or not isinstance(user, dict)
        or not isinstance(user.get("username"), str)
        or not isinstance(user.get("role"), str)
    ):
        return False

    st.session_state["access_token"] = token
    st.session_state["auth_user"] = user
    st.session_state["messages"] = []
    return True


def _clear_login() -> None:
    for key in ("access_token", "auth_user", "messages"):
        st.session_state.pop(key, None)


def _finish_google_login(backend_url: str) -> None:
    oauth_error = st.query_params.get("oauth_error")
    if oauth_error:
        messages = {
            "cancelled": "Google sign-in was cancelled.",
            "account_not_linked": (
                "This Google account is not linked to an existing Company AI user."
            ),
        }
        st.error(messages.get(oauth_error, "Google sign-in could not be completed."))
        st.query_params.clear()
        return

    code = st.query_params.get("oauth_code")
    if not code:
        return
    if not backend_url:
        st.error("Set COMPANY_AI_API_URL before completing Google sign-in.")
        st.query_params.clear()
        return

    try:
        response = httpx.post(
            f"{backend_url}/auth/google/exchange",
            json={"code": code},
            timeout=10.0,
        )
        response.raise_for_status()
        payload = response.json()
    except httpx.HTTPStatusError:
        st.error("Google sign-in expired or could not be verified. Please try again.")
    except httpx.RequestError:
        st.error("The authentication service is unavailable. Please try again.")
    except (json.JSONDecodeError, ValueError):
        st.error("The authentication service returned an unexpected response.")
    else:
        if not _store_login(payload):
            st.error("The authentication service returned an unexpected response.")
        else:
            st.query_params.clear()
            st.rerun()
    st.query_params.clear()


def _google_login_enabled(backend_url: str) -> bool:
    try:
        response = httpx.get(f"{backend_url}/auth/providers", timeout=5.0)
        response.raise_for_status()
        payload = response.json()
    except httpx.HTTPStatusError:
        st.sidebar.warning("Could not check Google sign-in availability.")
    except httpx.RequestError:
        st.sidebar.warning("Could not reach the authentication service.")
    except (json.JSONDecodeError, ValueError):
        st.sidebar.warning("The authentication service returned an unexpected response.")
    else:
        return isinstance(payload, dict) and payload.get("google_oauth_enabled") is True
    return False


def render_auth(backend_url: str) -> bool:
    _finish_google_login(backend_url)
    if not backend_url:
        st.sidebar.info("Set COMPANY_AI_API_URL in the terminal that starts Streamlit.")
        return False

    token = st.session_state.get("access_token")
    user = st.session_state.get("auth_user")
    if isinstance(token, str) and isinstance(user, dict):
        st.session_state.pop("login_password", None)
        st.session_state.pop("login_username", None)
        st.sidebar.success(f"Signed in as {user.get('username', 'user')}")
        st.sidebar.caption(f"Role: {user.get('role', 'unknown')}")
        if st.sidebar.button("Log out", key="logout"):
            _clear_login()
            st.rerun()
        return True

    st.sidebar.subheader("Sign in")
    with st.sidebar.form("login_form"):
        username = st.text_input("Username", key="login_username")
        password = st.text_input(
            "Password",
            type="password",
            key="login_password",
        )
        submitted = st.form_submit_button("Log in")

    if submitted:
        try:
            response = httpx.post(
                f"{backend_url}/auth/login",
                json={"username": username, "password": password},
                timeout=10.0,
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 401:
                st.sidebar.error("Incorrect username or password.")
            else:
                st.sidebar.error(
                    f"Login failed (HTTP {error.response.status_code}). Please try again."
                )
        except httpx.RequestError:
            st.sidebar.error("Could not reach the authentication service.")
        except (json.JSONDecodeError, ValueError):
            st.sidebar.error("The authentication service returned an unexpected response.")
        else:
            if _store_login(payload):
                st.rerun()
            st.sidebar.error("The authentication service returned an unexpected response.")

    if _google_login_enabled(backend_url):
        st.sidebar.link_button(
            "Login with Google",
            f"{backend_url}/auth/google/login",
            use_container_width=True,
        )
    return False
