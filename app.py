"""OfferShield - run with:  streamlit run app.py"""
import sqlite3
import streamlit as st
from modules import (awareness, dashboard, database, feedback, history, homepage, job_analysis, model_info, ui)
from modules.translations import LANGS, t

st.set_page_config(page_title="OfferShield", page_icon="🛡️", layout="wide")
ui.inject_css()

PAGES = {"home": homepage, "analyse": job_analysis, "dashboard": dashboard, "history": history,
         "awareness": awareness, "model": model_info, "feedback": feedback}

st.session_state.setdefault("lang", "en")
st.session_state.setdefault("page", "home")

with st.sidebar:
    st.markdown("## 🛡️ OfferShield")
    st.selectbox("Language / భాష / भाषा", list(LANGS), key="lang", format_func=lambda k: LANGS[k])
    lang = st.session_state["lang"]
    st.caption(t("tagline", lang))
    st.radio("Menu", list(PAGES), key="page", format_func=lambda p: t(f"nav_{p}", lang), label_visibility="collapsed")

try:
    database.init_db()
except (sqlite3.Error, OSError):
    st.error(t("err_db", lang))
    st.stop()

try:
    PAGES[st.session_state["page"]].render(lang)
except sqlite3.Error:
    st.error(t("err_db", lang))
except Exception:  # last-resort guard so users never see a raw traceback
    st.error(t("err_generic", lang))
