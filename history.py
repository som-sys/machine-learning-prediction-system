"""Remembers recent checks until the page is refreshed."""
import streamlit as st


def add(kind, file_name, row, risk):
    seen = st.session_state.setdefault("seen", {})
    current = (file_name, str(row))
    if seen.get(kind) == current:
        return  # Streamlit reruns a lot, so skip repeats
    seen[kind] = current

    past = st.session_state.setdefault("past", [])
    details = ", ".join(f"{name.replace('_', ' ')}: {value}" for name, value in row.items())
    past.insert(0, (kind.title(), risk, details))
    del past[20:]


def show():
    past = st.session_state.get("past", [])
    with st.container(key="history_box"):
        with st.expander(f"Recent checks ({len(past)})", expanded=True):
            if not past:
                st.caption("Nothing yet.")
                return
            with st.container(height=240, border=False):
                for kind, risk, details in past:
                    st.markdown(f"**{kind}: {risk:.0%} risk**")
                    st.caption(details)
            st.button("Clear", on_click=past.clear)
