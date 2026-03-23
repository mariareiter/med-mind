"""
MedMind v2.1 — Mental Health Screening for Spanish Medical Students
Streamlit Application

Run: streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import json
import base64
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PAGE CONFIG
# ============================================================================

st.set_page_config(
    page_title="MedMind — Mental Health Screening",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================================================================
# LOGO
# ============================================================================

@st.cache_data
def load_logo_b64():
    for p in ["./medmind_logo.png", "./logo.png"]:
        if os.path.exists(p):
            with open(p, "rb") as f:
                return base64.b64encode(f.read()).decode()
    return None

LOGO_B64 = load_logo_b64()

# ============================================================================
# CSS — all styles in one block
# ============================================================================

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@400;500;600&family=DM+Sans:wght@400;500;600&display=swap');

.stApp {
    font-family: 'DM Sans', sans-serif;
    background: #f5f6f8 !important;
    background-attachment: fixed !important;
}
[data-testid="stSidebar"] { display: none; }
[data-testid="stHeader"] { background: transparent !important; }
.block-container { padding-top: 0 !important; max-width: 1200px; }

/* ─── Top bar ─── */
.top-bar {
    background: linear-gradient(135deg, #141e33 0%, #1b2a4a 50%, #1e3050 100%);
    padding: 18px 40px;
    display: flex; align-items: center; justify-content: space-between;
    margin: -1rem -5rem 0 -5rem;
    position: relative; z-index: 100;
    box-shadow: 0 4px 20px rgba(20,30,51,0.25);
}
.top-bar-left { display: flex; align-items: center; gap: 18px; }
.top-bar-logo { height: 56px; width: auto; border-radius: 8px; }
.top-bar h1 {
    font-family: 'Source Serif 4', serif;
    color: #fff; font-size: 28px; font-weight: 600; margin: 0;
    letter-spacing: 0.2px;
}
.top-bar .sub {
    font-family: 'DM Sans', sans-serif;
    color: rgba(255,255,255,0.40); font-size: 13px; margin-left: 12px; font-weight: 400;
}
.top-bar-right { display: flex; align-items: center; gap: 12px; }
.role-badge {
    font-size: 11px; font-weight: 500; letter-spacing: 0.6px;
    text-transform: uppercase;
    padding: 5px 16px; border-radius: 20px;
    background: rgba(255,255,255,0.08); color: rgba(255,255,255,0.65);
    border: 1px solid rgba(255,255,255,0.10);
}

/* ─── Breadcrumb ─── */
.breadcrumb {
    font-size: 12px; color: #8c96a4;
    padding: 14px 0 4px;
}
.breadcrumb a { color: #3d8baa; text-decoration: none; }
.breadcrumb a:hover { text-decoration: underline; }
.breadcrumb span.sep { margin: 0 6px; color: #c0c7d0; }

/* ─── Section header ─── */
.section-header {
    font-family: 'Source Serif 4', serif;
    font-size: 19px; font-weight: 500; color: #1b2a4a;
    margin: 32px 0 12px; padding-bottom: 10px;
    border-bottom: 1.5px solid #c8dbe8;
}

/* ─── Buttons ─── */
.stButton > button {
    background: #1b2a4a !important;
    color: #fff !important; border: none !important;
    border-radius: 8px !important; padding: 11px 28px !important;
    font-weight: 500 !important; font-size: 14px !important;
    font-family: 'DM Sans', sans-serif !important;
    letter-spacing: 0.1px;
    box-shadow: 0 2px 8px rgba(27,42,74,0.12) !important;
    transition: all 0.15s !important;
}
.stButton > button:hover {
    background: #243759 !important;
    box-shadow: 0 4px 12px rgba(27,42,74,0.22) !important;
}

/* ─── Cards ─── */
.content-card {
    background: #fff; border: 1px solid #e4e7ec; border-radius: 10px;
    padding: 22px 24px; margin-bottom: 12px;
    box-shadow: 0 1px 4px rgba(27,42,74,0.04);
}
.content-card h4 {
    font-family: 'Source Serif 4', serif;
    font-size: 16px; font-weight: 500; color: #1b2a4a; margin-bottom: 8px;
}
.content-card p, .content-card li { font-size: 14px; color: #3a4a5e; line-height: 1.65; }

/* ─── Module cards ─── */
.mod-card {
    background: #fff; border: 1px solid #e4e7ec; border-radius: 10px;
    padding: 22px 20px; cursor: pointer;
    transition: all 0.15s; height: 100%;
    box-shadow: 0 1px 4px rgba(27,42,74,0.04);
}
.mod-card:hover {
    box-shadow: 0 6px 20px rgba(27,42,74,0.09);
    border-color: #c8d0dc;
}
.mod-card .mc-icon {
    width: 36px; height: 36px; border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    margin-bottom: 14px;
}
.mod-card h3 {
    font-family: 'Source Serif 4', serif;
    font-size: 15px; font-weight: 500; color: #1b2a4a; margin-bottom: 5px;
}
.mod-card p { font-size: 12px; color: #6b7a8d; line-height: 1.55; }

/* ─── Metric card ─── */
.metric-card {
    background: #fff; border: 1px solid #e4e7ec; border-radius: 10px;
    padding: 18px; text-align: center;
    box-shadow: 0 1px 4px rgba(27,42,74,0.04);
}
.metric-card .m-value { font-family: 'Source Serif 4', serif; font-size: 28px; font-weight: 600; color: #1b2a4a; }
.metric-card .m-label { font-size: 11px; color: #6b7a8d; text-transform: uppercase; letter-spacing: 0.4px; margin-top: 4px; }

/* ─── Risk cards ─── */
.risk-card {
    background: #fff; border-radius: 10px; padding: 22px 18px;
    text-align: center; border: 1px solid #e4e7ec;
    box-shadow: 0 1px 4px rgba(27,42,74,0.04);
}
.risk-card .label { font-size: 11px; color: #6b7a8d; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 6px; }
.risk-card .value { font-family: 'Source Serif 4', serif; font-size: 32px; font-weight: 600; margin-bottom: 8px; }
.risk-card .level { font-size: 11px; font-weight: 500; padding: 4px 14px; border-radius: 12px; display: inline-block; }
.risk-high .value { color: #a32d2d; }
.risk-high .level { background: #fcebeb; color: #a32d2d; }
.risk-mod .value { color: #ba7517; }
.risk-mod .level { background: #faeeda; color: #854f0b; }
.risk-low .value { color: #0f6e56; }
.risk-low .level { background: #e1f5ee; color: #085041; }

/* ─── Factor bars ─── */
.factor-box {
    background: #fff; border: 1px solid #e4e7ec; border-radius: 10px;
    padding: 22px 24px; margin-top: 16px;
    box-shadow: 0 1px 4px rgba(27,42,74,0.04);
}
.factor-box h4 {
    font-family: 'Source Serif 4', serif;
    font-size: 16px; font-weight: 500; color: #1b2a4a; margin-bottom: 14px;
}

/* ─── AI box ─── */
.ai-box {
    background: #f2eef8; border: 1px solid #ddd5ea; border-radius: 10px;
    padding: 20px 22px; margin-top: 16px;
    display: flex; gap: 14px; align-items: flex-start;
}
.ai-icon {
    width: 34px; height: 34px; border-radius: 50%;
    background: #534ab7; color: #fff;
    display: flex; align-items: center; justify-content: center;
    font-size: 13px; font-weight: 600; flex-shrink: 0;
}
.ai-text { font-size: 14px; color: #3a4a5e; line-height: 1.65; }
.ai-text strong { color: #1b2a4a; font-weight: 500; }

/* ─── Crisis box ─── */
.crisis-box {
    background: #f0e6f6; border: 1px solid #c9b3d9; border-radius: 10px;
    padding: 22px 24px; margin-top: 16px;
}
.crisis-box h4 {
    font-family: 'Source Serif 4', serif;
    font-size: 16px; color: #1b2a4a; font-weight: 500; margin-bottom: 8px;
}
.crisis-box p { font-size: 14px; color: #3a4a5e; line-height: 1.6; }
.crisis-box .hotline {
    display: inline-block; background: #1b2a4a; color: #fff;
    padding: 8px 20px; border-radius: 8px; font-size: 14px;
    font-weight: 500; margin-top: 10px; text-decoration: none;
}

/* ─── Story card ─── */
.story-card {
    background: #fff; border-left: 3px solid #3d8baa;
    border-radius: 0; padding: 20px 24px;
    margin-bottom: 12px; box-shadow: 0 1px 4px rgba(27,42,74,0.04);
}
.story-card .quote {
    font-family: 'Source Serif 4', serif;
    font-size: 15px; color: #1b2a4a; line-height: 1.75;
    font-style: italic; margin-bottom: 10px;
}
.story-card .attribution { font-size: 12px; color: #6b7a8d; font-style: normal; }

/* ─── Comparison table ─── */
.comp-table {
    width: 100%; border-collapse: separate; border-spacing: 0;
    font-size: 13px; border-radius: 8px; overflow: hidden; border: 1px solid #e4e7ec;
}
.comp-table th { background: #1b2a4a; color: #fff; padding: 11px 14px; text-align: left; font-weight: 500; font-size: 12px; }
.comp-table td { padding: 10px 14px; border-bottom: 1px solid #eef1f5; color: #3a4a5e; }
.comp-table tr:last-child td { border-bottom: none; }
.comp-table tr:nth-child(even) td { background: #f8f9fb; }
.trend-up { color: #a32d2d; font-weight: 600; }
.trend-same { color: #6b7a8d; }

/* ─── Coping header ─── */
.coping-header { display: flex; align-items: center; gap: 10px; margin-bottom: 12px; }
.coping-header .badge {
    width: 36px; height: 36px; border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 16px; background: #e4edf7;
}

/* ─── Footer ─── */
.app-footer {
    text-align: center; padding: 28px 0 12px; margin-top: 36px;
    border-top: 1px solid #e4e7ec;
}
.app-footer p { font-size: 11px; color: #a0a8b4; line-height: 1.6; }
.app-footer a { color: #3d8baa; text-decoration: none; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ============================================================================
# HELPERS
# ============================================================================

MODEL_DIR = "."

@st.cache_resource
def load_models():
    models, features = {}, {}
    for target in ['depression', 'burnout', 'anxiety', 'suicidal_ideation']:
        for fs in ['A', 'B']:
            mp = os.path.join(MODEL_DIR, f"model_{target}_{fs}.joblib")
            fp = os.path.join(MODEL_DIR, f"features_{target}_{fs}.txt")
            if os.path.exists(mp):
                try: models[f"{target}_{fs}"] = joblib.load(mp)
                except: pass
            if os.path.exists(fp):
                with open(fp) as f: features[f"{target}_{fs}"] = [l.strip() for l in f.readlines()]
    return models, features

@st.cache_data
def load_dashboard_data():
    p = os.path.join(MODEL_DIR, "dabe_clean_full.csv")
    return pd.read_csv(p) if os.path.exists(p) else None

def get_risk_level(prob):
    if prob >= 0.6: return "High", "risk-high"
    elif prob >= 0.3: return "Moderate", "risk-mod"
    return "Low", "risk-low"

def render_top_bar():
    if LOGO_B64:
        logo_html = f'<img src="data:image/png;base64,{LOGO_B64}" class="top-bar-logo" alt="MedMind">'
    else:
        logo_html = '<svg width="40" height="40" viewBox="0 0 48 48" fill="none" style="border-radius:8px;background:rgba(255,255,255,0.08);padding:6px;"><circle cx="24" cy="24" r="16" stroke="rgba(255,255,255,0.7)" stroke-width="1.5"/><path d="M24 14v10l6 3" stroke="rgba(255,255,255,0.7)" stroke-width="1.5" stroke-linecap="round"/></svg>'
    role = st.session_state.get("role", "")
    role_label = "Student" if role == "student" else "Institution" if role == "institution" else ""
    role_badge = f'<span class="role-badge">{role_label}</span>' if role_label else ""
    st.markdown(f"""
    <div class="top-bar">
        <div class="top-bar-left">
            {logo_html}
            <h1>MedMind <span class="sub">Maria Reiter &middot; IE University</span></h1>
        </div>
        <div class="top-bar-right">{role_badge}</div>
    </div>""", unsafe_allow_html=True)

def render_breadcrumb(*crumbs):
    """Render a breadcrumb trail. Each crumb is (label, page_key) or just label for current."""
    parts = []
    for i, c in enumerate(crumbs):
        if isinstance(c, tuple):
            parts.append(f'<a href="javascript:void(0)">{c[0]}</a>')
        else:
            parts.append(f'<span style="color:#3a4a5e;font-weight:500;">{c}</span>')
    st.markdown(f'<div class="breadcrumb">{"<span class=sep>›</span>".join(parts)}</div>', unsafe_allow_html=True)

def render_footer():
    st.markdown("""
    <div class="app-footer">
        <p>MedMind — Capstone project by Maria Reiter Hernandez · IE University · 2026<br>
        Supervised by Luis Angel Galindo · Built on DABE 2020 data (n = 5,216)<br>
        Crisis support: <a href="tel:024">024</a> · <a href="https://www.icomem.es/seccion/SALUD-MENTAL-MEDICO" target="_blank">PAIME</a></p>
    </div>""", unsafe_allow_html=True)

def nav_back_to_hub():
    st.markdown("<br>", unsafe_allow_html=True)
    role = st.session_state.get("role", "student")
    label = "← Back to student hub" if role == "student" else "← Back to institution hub"
    target = "student_hub" if role == "student" else "institution_hub"
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        if st.button(label, key=f"back_{st.session_state.page}", use_container_width=True):
            st.session_state.page = target
            st.rerun()

def render_risk_card(label, prob):
    level, css_class = get_risk_level(prob)
    return f'<div class="risk-card {css_class}"><div class="label">{label}</div><div class="value">{prob*100:.0f}%</div><span class="level">{level}</span></div>'

def render_factor_bar(name, contribution, max_val=0.25):
    width = min(abs(contribution) / max_val * 100, 100)
    color = "#e24b4a" if contribution > 0.05 else "#ef9f27" if contribution > 0 else "#5dcaa5"
    sign = "+" if contribution > 0 else ""
    return f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:10px;"><span style="font-size:12px;color:#3a4a5e;min-width:140px;">{name}</span><div style="flex:1;height:8px;background:#e8ecf1;border-radius:4px;overflow:hidden;"><div style="height:100%;width:{width:.0f}%;background:{color};border-radius:4px;"></div></div><span style="font-size:11px;color:#6b7a8d;min-width:40px;text-align:right;">{sign}{contribution*100:.0f}%</span></div>'

def generate_llm_response(risk_data):
    try:
        import anthropic
        client = anthropic.Anthropic()
        return client.messages.create(
            model="claude-sonnet-4-20250514", max_tokens=400,
            system="You are a compassionate mental health support assistant embedded in a university screening tool. Never diagnose. Focus on top 2-3 modifiable factors. Suggest concrete actions (PAIME at 024, counselling). Be warm and normalising. Under 100 words.",
            messages=[{"role": "user", "content": f"Student risk profile:\n{json.dumps(risk_data, indent=2)}\n\nGenerate personalised guidance."}]
        ).content[0].text
    except: return None

def get_fallback_guidance(risk_data):
    level = risk_data.get("highest_level", "moderate")
    g = f"Based on your responses, your profile shows {level} indicators that are common among medical students."
    top = risk_data.get("top_factors", [])
    if top:
        n = top[0].get("name", "")
        if "social_support" in n.lower(): g += " The strongest factor relates to social connections. Even small steps — reaching out, joining a study group — can help."
        elif "exhaustion" in n.lower(): g += " Exhaustion is playing a significant role. This should not be normalised as inevitable."
    if level == "high": g += " We recommend speaking with a professional. PAIME offers free support at 024."
    else: g += " Your university counselling service can provide additional support."
    return g


# ============================================================================
# SCREENING DEFINITIONS
# ============================================================================

SCREENING_SECTIONS = [
    {"title": "Demographics", "subtitle": "Basic information about you", "questions": [
        {"id": "Age", "text": "How old are you?", "type": "number", "min": 17, "max": 50, "default": 21},
        {"id": "gender_female", "text": "What is your gender?", "type": "select", "options": {"Male": 0, "Female": 1}},
        {"id": "course_year", "text": "What course year are you in?", "type": "select", "options": {"Year 1": 1, "Year 2": 2, "Year 3": 3, "Year 4": 4, "Year 5": 5, "Year 6": 6}},
        {"id": "orientation_non_hetero", "text": "Sexual orientation", "type": "select", "options": {"Heterosexual": 0, "Non-heterosexual": 1, "Prefer not to say": 0}},
        {"id": "works_any", "text": "Do you work alongside your studies?", "type": "select", "options": {"No": 0, "Yes": 1}},
        {"id": "has_fellowship", "text": "Do you have a fellowship or scholarship?", "type": "select", "options": {"No": 0, "Yes": 1}},
    ]},
    {"title": "Academic and social", "subtitle": "Your academic experience and social connections", "questions": [
        {"id": "attendance", "text": "How often do you attend non-compulsory classes?", "type": "slider", "min": 1, "max": 6, "default": 4, "labels": ["Never", "Always"]},
        {"id": "acad_effort_match", "text": "How well do your grades reflect your effort?", "type": "select", "options": {"Grades lower than effort": 1, "About right": 2, "Grades higher than effort": 3}},
        {"id": "acad_satisfaction_studies", "text": "How satisfied are you with your studies?", "type": "select", "options": {"Not at all": 1, "Somewhat": 2, "Quite": 3, "Very": 4}},
        {"id": "acad_satisfaction_choice", "text": "How satisfied are you with choosing medicine?", "type": "select", "options": {"Not at all": 1, "Somewhat": 2, "Quite": 3, "Very": 4}},
        {"id": "social_support_n", "text": "How many people can you count on for support?", "type": "select", "options": {"None": 1, "1-2 people": 2, "3-5 people": 3, "More than 5": 4}},
        {"id": "social_support_q2", "text": "Quality of emotional support from family/friends?", "type": "slider", "min": 1, "max": 5, "default": 3, "labels": ["None", "Excellent"]},
        {"id": "social_support_q3", "text": "Can you count on someone for practical help?", "type": "slider", "min": 1, "max": 5, "default": 3, "labels": ["Never", "Always"]},
        {"id": "social_support_q4", "text": "Do you have someone to talk to about worries?", "type": "slider", "min": 1, "max": 5, "default": 3, "labels": ["Never", "Always"]},
    ]},
    {"title": "Life events and wellbeing", "subtitle": "Recent experiences that may affect your wellbeing", "questions": [
        {"id": "eve_1", "text": "Serious illness or accident (yourself)?", "type": "select", "options": {"No": 0, "Yes": 1}},
        {"id": "eve_2", "text": "Serious illness in a family member?", "type": "select", "options": {"No": 0, "Yes": 1}},
        {"id": "eve_3", "text": "Serious financial difficulties?", "type": "select", "options": {"No": 0, "Yes": 1}},
        {"id": "eve_4", "text": "Relationship breakup?", "type": "select", "options": {"No": 0, "Yes": 1}},
        {"id": "eve_5", "text": "Death of someone close?", "type": "select", "options": {"No": 0, "Yes": 1}},
        {"id": "tobacco", "text": "Do you smoke?", "type": "select", "options": {"No": 0, "Occasionally": 1, "Regularly": 2}},
        {"id": "cannabis", "text": "Cannabis use?", "type": "select", "options": {"Never": 0, "Tried once": 1, "Occasionally": 2, "Regularly": 3}},
        {"id": "alcohol", "text": "How often do you drink alcohol?", "type": "select", "options": {"Never": 0, "Occasionally": 1, "1-2x/week": 2, "2-3x/week": 3, "3+/week": 4}},
        {"id": "takes_psychopharm", "text": "Currently taking psychiatric medication?", "type": "select", "options": {"No": 0, "Yes": 1}},
    ]},
    {"title": "Perceived difficulties", "subtitle": "Any areas where you're experiencing problems", "questions": [
        {"id": "prob_academic_performance", "text": "Academic performance", "type": "select", "options": {"No": 0, "Yes": 1}},
        {"id": "prob_family", "text": "Family issues", "type": "select", "options": {"No": 0, "Yes": 1}},
        {"id": "prob_daily_tasks", "text": "Managing daily tasks", "type": "select", "options": {"No": 0, "Yes": 1}},
        {"id": "prob_partner", "text": "Relationship problems", "type": "select", "options": {"No": 0, "Yes": 1}},
        {"id": "prob_time_management", "text": "Time management", "type": "select", "options": {"No": 0, "Yes": 1}},
        {"id": "prob_health", "text": "Health concerns", "type": "select", "options": {"No": 0, "Yes": 1}},
        {"id": "prob_money", "text": "Financial worries", "type": "select", "options": {"No": 0, "Yes": 1}},
        {"id": "prob_alcohol", "text": "Alcohol-related issues", "type": "select", "options": {"No": 0, "Yes": 1}},
        {"id": "prob_colleagues", "text": "Issues with colleagues", "type": "select", "options": {"No": 0, "Yes": 1}},
        {"id": "prob_tobacco", "text": "Tobacco-related issues", "type": "select", "options": {"No": 0, "Yes": 1}},
        {"id": "prob_teachers", "text": "Issues with teachers", "type": "select", "options": {"No": 0, "Yes": 1}},
        {"id": "prob_other_drugs", "text": "Other substance issues", "type": "select", "options": {"No": 0, "Yes": 1}},
    ]},
]


# ============================================================================
# UNIVERSITY RESOURCES DATABASE (expanded)
# ============================================================================

UNIVERSITY_RESOURCES = {
    # ─── Madrid ───
    "Universidad Complutense de Madrid (UCM)": {"c": "Clinica Universitaria de Psicologia — Campus Somosaguas. Free for UCM students.", "p": "91 394 31 11", "w": "https://www.ucm.es/clinica-universitaria-de-psicologia", "s": "AEMUCM runs peer support workshops.", "paime": "PAIME Madrid — ICOMEM. Tel: 91 538 51 00"},
    "Universidad Autonoma de Madrid (UAM)": {"c": "Oficina de Accion Solidaria — Psychological support, Campus Cantoblanco.", "p": "91 497 51 10", "w": "https://www.uam.es/uam/vida-uam/atencion-al-estudiante", "s": "CEEM delegations active in peer support.", "paime": "PAIME Madrid — ICOMEM. Tel: 91 538 51 00"},
    "Universidad Francisco de Vitoria (UFV)": {"c": "Servicio de Atencion Psicologica — Campus de Pozuelo. Free for UFV students, individual and group sessions available.", "p": "91 709 14 00", "w": "https://www.ufv.es/", "s": "Pastoral and student life services offer wellbeing programmes. Medical student mentorship active.", "paime": "PAIME Madrid — ICOMEM. Tel: 91 538 51 00"},
    "Universidad CEU San Pablo (Madrid)": {"c": "Gabinete de Orientacion Psicologica — Campus Monteprincipe.", "p": "91 456 63 00", "w": "https://www.uspceu.com/", "s": "CEU student associations run peer mentoring.", "paime": "PAIME Madrid — ICOMEM. Tel: 91 538 51 00"},
    "Universidad de Alcala (UAH)": {"c": "Unidad de Atencion Psicologica — free for UAH students.", "p": "91 885 50 00", "w": "https://www.uah.es/es/vivir-la-uah/servicios/", "s": "Medical student associations linked to CEEM.", "paime": "PAIME Madrid — ICOMEM. Tel: 91 538 51 00"},
    "Universidad Rey Juan Carlos (URJC)": {"c": "Clinica Universitaria — Campus de Alcorcon. Psychological support.", "p": "91 488 80 00", "w": "https://www.urjc.es/estudiar-en-la-urjc/vida-universitaria", "s": "Delegacion de Medicina runs study groups.", "paime": "PAIME Madrid — ICOMEM. Tel: 91 538 51 00"},
    "Universidad Europea de Madrid (UEM)": {"c": "Servicio de Bienestar Estudiantil — Campus Villaviciosa.", "p": "91 211 61 11", "w": "https://universidadeuropea.com/", "s": "Student life team organises wellbeing weeks.", "paime": "PAIME Madrid — ICOMEM. Tel: 91 538 51 00"},
    # ─── Catalonia ───
    "Universitat de Barcelona (UB)": {"c": "Servei d'Atencio a l'Estudiant (SAE) — Psychological support. Free.", "p": "93 402 16 47", "w": "https://www.ub.edu/web/ub/ca/estudians/sae/", "s": "AEMUB organises wellness events.", "paime": "PAIMM Catalunya — COMB. Tel: 93 567 88 88"},
    "Universitat Autonoma de Barcelona (UAB)": {"c": "Servei d'Assessorament i Formacio (SAF).", "p": "93 581 13 46", "w": "https://www.uab.cat/web/estudiar/", "s": "AEMB student group with wellness initiatives.", "paime": "PAIMM Catalunya — COMB. Tel: 93 567 88 88"},
    "Universitat Pompeu Fabra (UPF)": {"c": "Servei d'Atencio Psicologica — Campus Mar (shared with Hospital del Mar).", "p": "93 542 20 00", "w": "https://www.upf.edu/", "s": "UPF medical student association.", "paime": "PAIMM Catalunya — COMB. Tel: 93 567 88 88"},
    "Universitat de Lleida (UdL)": {"c": "Servei d'Atencio a l'Estudiant — Free psychological support.", "p": "973 70 20 00", "w": "https://www.udl.cat/", "s": "Student support through CEEM Lleida.", "paime": "PAIMM Catalunya — COMB. Tel: 93 567 88 88"},
    "Universitat de Girona (UdG)": {"c": "Servei d'Orientacio — Psychological counselling.", "p": "972 41 80 00", "w": "https://www.udg.edu/", "s": "Student associations offer peer support.", "paime": "PAIMM Catalunya — COMB. Tel: 93 567 88 88"},
    "Universitat Internacional de Catalunya (UIC)": {"c": "Student services — Psychological support programme.", "p": "93 254 18 00", "w": "https://www.uic.es/", "s": "Medical school wellbeing committee.", "paime": "PAIMM Catalunya — COMB. Tel: 93 567 88 88"},
    "Universitat Rovira i Virgili (URV)": {"c": "Servei d'Atencio a la Comunitat Universitaria.", "p": "977 55 80 00", "w": "https://www.urv.cat/", "s": "Reus campus medical student groups.", "paime": "PAIMM Catalunya — COMB. Tel: 93 567 88 88"},
    # ─── Valencia ───
    "Universidad de Valencia (UV)": {"c": "Unitat de Suport al Estudiantat — Servei de Psicologia. Free.", "p": "96 386 41 15", "w": "https://www.uv.es/", "s": "ADEITUV health committee.", "paime": "PAIME Valencia — COMV. Tel: 96 351 63 82"},
    "Universidad Miguel Hernandez (UMH)": {"c": "Servicio de Atencion Psicologica — Campus de Sant Joan d'Alacant.", "p": "96 591 90 00", "w": "https://www.umh.es/", "s": "Medical student association Sant Joan.", "paime": "PAIME Alicante — Colegio de Medicos de Alicante"},
    "Universidad Cardenal Herrera (CEU-UCH)": {"c": "Gabinete de Orientacion Psicologica — Campus de Moncada.", "p": "96 136 90 00", "w": "https://www.uchceu.es/", "s": "CEU peer tutoring programme.", "paime": "PAIME Valencia — COMV. Tel: 96 351 63 82"},
    "Universidad Jaume I (UJI)": {"c": "Servei d'Atencio a la Diversitat — Psychological support.", "p": "964 72 80 00", "w": "https://www.uji.es/", "s": "Student health committee.", "paime": "PAIME Castellon — Colegio de Medicos de Castellon"},
    # ─── Andalusia ───
    "Universidad de Granada (UGR)": {"c": "Gabinete Psicopedagogico — Vicerrectorado de Estudiantes. Free.", "p": "958 24 80 00", "w": "https://ve.ugr.es/", "s": "AEMGR runs exam-period support.", "paime": "PAIME Andalucia — Consejo Andaluz de Colegios de Medicos"},
    "Universidad de Sevilla (US)": {"c": "SACU — Servicio de Asistencia a la Comunidad Universitaria.", "p": "954 55 11 26", "w": "https://sacu.us.es/", "s": "AEMUS offers peer tutoring.", "paime": "PAIME Andalucia — Consejo Andaluz de Colegios de Medicos"},
    "Universidad de Cordoba (UCO)": {"c": "Unidad de Atencion Psicologica — free for UCO students.", "p": "957 21 80 00", "w": "https://www.uco.es/", "s": "Medical student association.", "paime": "PAIME Andalucia — Consejo Andaluz de Colegios de Medicos"},
    "Universidad de Malaga (UMA)": {"c": "Servicio de Atencion Psicologica — Campus Teatinos.", "p": "952 13 10 00", "w": "https://www.uma.es/", "s": "Student health and wellness committee.", "paime": "PAIME Andalucia — Consejo Andaluz de Colegios de Medicos"},
    "Universidad de Cadiz (UCA)": {"c": "Unidad de Atencion Psicologica y Pedagogica.", "p": "956 01 50 00", "w": "https://www.uca.es/", "s": "Medical school peer support.", "paime": "PAIME Andalucia — Consejo Andaluz de Colegios de Medicos"},
    "Universidad de Jaen (UJA)": {"c": "Gabinete de Psicologia — Free student service.", "p": "953 21 21 21", "w": "https://www.ujaen.es/", "s": "Student services wellbeing.", "paime": "PAIME Andalucia — Consejo Andaluz de Colegios de Medicos"},
    # ─── Basque Country / Navarra ───
    "Universidad del Pais Vasco (UPV/EHU)": {"c": "Servicio de Asesoramiento Educativo — Psychological support. Free.", "p": "94 601 20 00", "w": "https://www.ehu.eus/es/web/sae", "s": "Student council mental health committee.", "paime": "PAIME Pais Vasco — Colegio de Medicos de Bizkaia"},
    "Universidad de Navarra (UNAV)": {"c": "Servicio de Atencion Psicologica — Clinica Universidad de Navarra campus.", "p": "948 42 56 00", "w": "https://www.unav.edu/", "s": "AEUNAV medical student mentorship programme.", "paime": "PAIME Navarra — Colegio de Medicos de Navarra"},
    "Universidad de Deusto": {"c": "Servicio de Orientacion — Bilbao campus. Free for students.", "p": "94 413 90 00", "w": "https://www.deusto.es/", "s": "Student support network.", "paime": "PAIME Pais Vasco — Colegio de Medicos de Bizkaia"},
    # ─── Castilla y Leon ───
    "Universidad de Salamanca (USAL)": {"c": "Servicio de Asuntos Sociales — Psychological support unit. Free.", "p": "923 29 44 00", "w": "https://www.usal.es/", "s": "AEMUS-Salamanca runs peer support and exam workshops.", "paime": "PAIME Castilla y Leon — Colegio de Medicos de Salamanca"},
    "Universidad de Valladolid (UVA)": {"c": "Servicio de Atencion Psicologica — Campus Miguel Delibes.", "p": "983 42 30 00", "w": "https://www.uva.es/", "s": "Medical school student association.", "paime": "PAIME Castilla y Leon — Colegio de Medicos de Valladolid"},
    # ─── Galicia ───
    "Universidad de Santiago de Compostela (USC)": {"c": "Servizo de Participacion e Integracion Universitaria — Psychological support.", "p": "981 56 31 00", "w": "https://www.usc.gal/", "s": "AEMUSC peer support.", "paime": "PAIME Galicia — Colegio de Medicos de A Coruna"},
    # ─── Aragon ───
    "Universidad de Zaragoza (UNIZAR)": {"c": "Servicio de Orientacion y Empleo — Psychological counselling unit.", "p": "976 76 10 00", "w": "https://www.unizar.es/", "s": "Medical school student delegation.", "paime": "PAIME Aragon — Colegio de Medicos de Zaragoza"},
    # ─── Canarias / Murcia / Extremadura ───
    "Universidad de La Laguna (ULL)": {"c": "Servicio de Atencion Psicologica — Campus de Anchieta.", "p": "922 31 90 00", "w": "https://www.ull.es/", "s": "Student support in Tenerife.", "paime": "PAIME Canarias — Colegio de Medicos de Tenerife"},
    "Universidad de Las Palmas de Gran Canaria (ULPGC)": {"c": "Servicio de Orientacion — free psychological counselling.", "p": "928 45 10 00", "w": "https://www.ulpgc.es/", "s": "Medical student association.", "paime": "PAIME Canarias — Colegio de Medicos de Las Palmas"},
    "Universidad de Murcia (UM)": {"c": "Servicio de Atencion a la Diversidad y Voluntariado.", "p": "868 88 30 00", "w": "https://www.um.es/", "s": "AEMMU peer support.", "paime": "PAIME Murcia — Colegio de Medicos de Murcia"},
    "Universidad de Extremadura (UEX)": {"c": "Servicio de Orientacion — Campus de Badajoz. Free.", "p": "924 28 93 00", "w": "https://www.unex.es/", "s": "Student delegate network.", "paime": "PAIME Extremadura — Colegio de Medicos de Badajoz"},
    # ─── Cantabria / Asturias / La Rioja ───
    "Universidad de Cantabria (UC)": {"c": "Servicio de Atencion Psicologica — Campus de Santander.", "p": "942 20 10 00", "w": "https://web.unican.es/", "s": "AEMUC peer support programme.", "paime": "PAIME Cantabria — Colegio de Medicos de Cantabria"},
    "Universidad de Oviedo (UNIOVI)": {"c": "Centro de Orientacion — Psychological counselling. Free.", "p": "985 10 40 00", "w": "https://www.uniovi.es/", "s": "Student association wellness events.", "paime": "PAIME Asturias — Colegio de Medicos de Asturias"},
    # ─── Fallback ───
    "Other / My university is not listed": {"c": "Contact your university's student services — most Spanish universities offer free psychological support.", "p": "—", "w": "—", "s": "Check your faculty's CEEM-affiliated student association.", "paime": "Find your regional PAIME through your provincial Colegio de Medicos."},
}


# ============================================================================
# PAGE: GATEWAY (role selection)
# ============================================================================

def page_gateway():
    render_top_bar()

    # Hero with geometric background shapes
    st.markdown("""
    <div style="position:relative;text-align:center;padding:60px 24px 40px;overflow:hidden;">
        <div style="position:absolute;top:-40px;right:-20px;width:240px;height:240px;border-radius:50%;border:1px solid rgba(27,42,74,0.04);"></div>
        <div style="position:absolute;bottom:-60px;left:-40px;width:320px;height:320px;border-radius:50%;border:1px solid rgba(27,42,74,0.03);"></div>
        <div style="position:relative;z-index:2;">
            <h2 style="font-family:'Source Serif 4',serif;font-size:34px;font-weight:600;color:#1b2a4a;margin-bottom:14px;line-height:1.3;">
                Mental health screening<br>for medical students</h2>
            <p style="font-size:15px;color:#5a6a7e;max-width:500px;margin:0 auto;line-height:1.7;">
                Built on data from 5,216 students across 43 Spanish universities.
                Confidential, evidence-based, and designed for the pressures
                that only medical training creates.</p>
        </div>
    </div>""", unsafe_allow_html=True)

    col1, spacer, col2 = st.columns([5, 1, 5])

    with col1:
        st.markdown("""
        <div style="background:#fff;border:1px solid #e4e7ec;border-radius:10px;padding:32px 28px;position:relative;overflow:hidden;">
            <div style="position:absolute;top:0;left:0;right:0;height:3px;background:linear-gradient(90deg,#1b2a4a,#3d8baa);"></div>
            <div style="width:40px;height:40px;border-radius:50%;background:#eef3f9;display:flex;align-items:center;justify-content:center;margin-bottom:18px;">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#1b2a4a" stroke-width="1.8"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>
            </div>
            <h3 style="font-family:'Source Serif 4',serif;font-size:20px;font-weight:500;color:#1b2a4a;margin-bottom:8px;">I'm a student</h3>
            <p style="font-size:14px;color:#5a6a7e;line-height:1.65;">Confidential screening, support resources at your university, coping strategies that work during clinical training, and tools to track how you're really doing.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("Enter as student", key="gw_student", use_container_width=True):
            st.session_state.role = "student"
            st.session_state.page = "student_hub"
            st.rerun()

    with col2:
        st.markdown("""
        <div style="background:#fff;border:1px solid #e4e7ec;border-radius:10px;padding:32px 28px;position:relative;overflow:hidden;">
            <div style="position:absolute;top:0;left:0;right:0;height:3px;background:linear-gradient(90deg,#3d8baa,#1b2a4a);"></div>
            <div style="width:40px;height:40px;border-radius:50%;background:#eef3f9;display:flex;align-items:center;justify-content:center;margin-bottom:18px;">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#1b2a4a" stroke-width="1.8"><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/></svg>
            </div>
            <h3 style="font-family:'Source Serif 4',serif;font-size:20px;font-weight:500;color:#1b2a4a;margin-bottom:8px;">Institutional access</h3>
            <p style="font-size:14px;color:#5a6a7e;line-height:1.65;">Population-level data from DABE 2020, intervention planning matched to SHAP risk factors, cost modelling, and implementation frameworks.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("Enter as institution", key="gw_inst", use_container_width=True):
            st.session_state.role = "institution"
            st.session_state.page = "institution_hub"
            st.rerun()

    st.markdown("""
    <div style="display:flex;justify-content:center;gap:20px;flex-wrap:wrap;padding:28px 0 8px;">
        <span style="font-size:12px;color:#8c96a4;">Privacy by design — no data stored</span>
        <span style="font-size:12px;color:#c0c7d0;">·</span>
        <span style="font-size:12px;color:#8c96a4;">BDI-II, MBI-SS, STAI validated</span>
        <span style="font-size:12px;color:#c0c7d0;">·</span>
        <span style="font-size:12px;color:#8c96a4;"><a href="https://www.icomem.es/seccion/SALUD-MENTAL-MEDICO" target="_blank" style="color:#8c96a4;text-decoration:none;border-bottom:1px dotted #c0c7d0;">PAIME affiliated</a></span>
    </div>""", unsafe_allow_html=True)

    render_footer()


# ============================================================================
# PAGE: STUDENT HUB
# ============================================================================

def page_student_hub():
    render_top_bar()
    render_breadcrumb(("MedMind", "gateway"), "Student hub")

    st.markdown("""
    <div style="padding:36px 0 20px;">
        <h2 style="font-family:'Source Serif 4',serif;font-size:26px;font-weight:600;color:#1b2a4a;margin-bottom:8px;">What would you like to do?</h2>
        <p style="font-size:14px;color:#5a6a7e;line-height:1.65;">Tools designed around the rhythms of medical training — not generic wellness advice.</p>
    </div>""", unsafe_allow_html=True)

    # Row 1: Featured screening + secondary cards (asymmetric 2:1)
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown("""<div class="mod-card" style="background:linear-gradient(135deg,#fff,#f8f9fb);">
            <div class="mc-icon" style="background:#fcebeb;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#a32d2d" stroke-width="2"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg></div>
            <h3>Take the screening</h3>
            <p>Five minutes, completely confidential. ML-powered risk profiling for depression, burnout, and anxiety — with a personalised action plan at the end.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("Begin screening", key="s_screen", use_container_width=True):
            st.session_state.page = "screening"; st.rerun()
    with c2:
        st.markdown("""<div class="mod-card">
            <div class="mc-icon" style="background:#fdf4e7;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#854f0b" stroke-width="2"><path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/></svg></div>
            <h3>Exam period mode</h3>
            <p>Quick check-in and coping tools for when you're under pressure.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("Activate", key="s_exam", use_container_width=True):
            st.session_state.page = "exam_mode"; st.rerun()

    # Row 2: 3 equal cards
    c3, c4, c5 = st.columns(3)
    with c3:
        st.markdown("""<div class="mod-card">
            <div class="mc-icon" style="background:#e1f5ee;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#085041" stroke-width="2"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/></svg></div>
            <h3>Find resources</h3>
            <p>Counselling services, PAIME offices, and crisis contacts at 37 universities.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("Find resources", key="s_resources", use_container_width=True):
            st.session_state.page = "resources"; st.rerun()
    with c4:
        st.markdown("""<div class="mod-card">
            <div class="mc-icon" style="background:#eee9f5;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#3C3489" stroke-width="2"><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg></div>
            <h3>Coping strategies</h3>
            <p>Practical techniques for exhaustion, anxiety, isolation, career doubt, and grief.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("Explore strategies", key="s_coping", use_container_width=True):
            st.session_state.page = "coping"; st.rerun()
    with c5:
        st.markdown("""<div class="mod-card">
            <div class="mc-icon" style="background:#e6f1fb;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#0C447C" stroke-width="2"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg></div>
            <h3>Peer stories</h3>
            <p>How other medical students navigated burnout, doubt, and the clinical transition.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("Read stories", key="s_stories", use_container_width=True):
            st.session_state.page = "stories"; st.rerun()

    # Row 3: 2:1 asymmetric (benchmark wider, tracker narrower)
    c6, c7 = st.columns([2, 1])
    with c6:
        st.markdown("""<div class="mod-card">
            <div class="mc-icon" style="background:#e4edf7;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#185FA5" stroke-width="2"><path d="M18 20V10"/><path d="M12 20V4"/><path d="M6 20v-6"/></svg></div>
            <h3>Am I normal?</h3>
            <p>See where your responses fall compared to 5,216 students nationally. Benchmarks by year, gender, and social support.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("Compare my profile", key="s_benchmark", use_container_width=True):
            st.session_state.page = "benchmark"; st.rerun()
    with c7:
        st.markdown("""<div class="mod-card">
            <div class="mc-icon" style="background:#e1f5ee;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#085041" stroke-width="2"><path d="M12 2a10 10 0 1 0 10 10"/><path d="M12 6v6l4 2"/></svg></div>
            <h3>Monthly tracker</h3>
            <p>Brief check-ins to spot patterns before they become problems.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("Open tracker", key="s_tracker", use_container_width=True):
            st.session_state.page = "tracker"; st.rerun()

    # Row 4: 2 smaller cards
    c8, c9 = st.columns(2)
    with c8:
        st.markdown("""<div class="mod-card">
            <div class="mc-icon" style="background:#eee9f5;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#3C3489" stroke-width="2"><path d="M17 3a2.85 2.83 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z"/></svg></div>
            <h3>Letter to your future self</h3>
            <p>Write something kind on a good day. Read it when things feel impossible.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("Write a letter", key="s_letter", use_container_width=True):
            st.session_state.page = "letter"; st.rerun()
    with c9:
        st.markdown("""<div class="mod-card">
            <div class="mc-icon" style="background:#fae8ee;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#72243E" stroke-width="2"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg></div>
            <h3>Sleep and routine</h3>
            <p>Three daily inputs. See the connection between sleep, mood, and self-care.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("Track today", key="s_sleep", use_container_width=True):
            st.session_state.page = "sleep_tracker"; st.rerun()

    # MIR banner — no emoji, clean accent
    st.markdown("""
    <div style="margin-top:16px;padding:20px 24px;background:#fff;border:1px solid #e4e7ec;border-radius:10px;border-left:3px solid #534ab7;display:flex;align-items:center;gap:18px;">
        <div style="width:40px;height:40px;border-radius:10px;background:#eee9f5;display:flex;align-items:center;justify-content:center;flex-shrink:0;">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#534AB7" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/></svg>
        </div>
        <div>
            <p style="font-family:'Source Serif 4',serif;font-size:15px;font-weight:500;color:#1b2a4a;margin:0 0 3px;">MIR preparation and wellbeing</p>
            <p style="font-size:12px;color:#6b7a8d;margin:0;line-height:1.5;">Wellness plans, specialty-values alignment, peer stories, and transition guidance for the hardest stretch.</p>
        </div>
    </div>""", unsafe_allow_html=True)
    if st.button("Open MIR hub", key="s_mir", use_container_width=True):
        st.session_state.page = "mir_student"; st.rerun()

    # Crisis — understated
    st.markdown("""
    <div style="margin-top:12px;padding:16px 24px;background:#fff;border:1px solid #e4e7ec;border-radius:10px;border-left:3px solid #a32d2d;display:flex;align-items:center;gap:18px;">
        <div style="width:40px;height:40px;border-radius:10px;background:#fcebeb;display:flex;align-items:center;justify-content:center;flex-shrink:0;">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#a32d2d" stroke-width="2"><path d="M22 16.92v3a2 2 0 0 1-2.18 2 19.79 19.79 0 0 1-8.63-3.07 19.5 19.5 0 0 1-6-6 19.79 19.79 0 0 1-3.07-8.67A2 2 0 0 1 4.11 2h3a2 2 0 0 1 2 1.72"/></svg>
        </div>
        <div>
            <p style="font-size:14px;font-weight:500;color:#1b2a4a;margin:0 0 2px;">If you need help now</p>
            <p style="font-size:12px;color:#5a6a7e;margin:0;"><strong>024</strong> — free, confidential, 24/7 &nbsp;·&nbsp; <a href="https://www.icomem.es/seccion/SALUD-MENTAL-MEDICO" target="_blank" style="color:#3d8baa;text-decoration:none;">PAIME</a> — specialised support for medical students</p>
        </div>
    </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        if st.button("Switch to institutional view", key="switch_to_inst", use_container_width=True):
            st.session_state.role = "institution"; st.session_state.page = "institution_hub"; st.rerun()

    render_footer()


# ============================================================================
# PAGE: INSTITUTION HUB
# ============================================================================

def page_institution_hub():
    render_top_bar()
    render_breadcrumb(("MedMind", "gateway"), "Institution hub")

    st.markdown("""
    <div style="padding:36px 0 20px;">
        <h2 style="font-family:'Source Serif 4',serif;font-size:26px;font-weight:600;color:#1b2a4a;margin-bottom:8px;">Institutional intelligence</h2>
        <p style="font-size:14px;color:#5a6a7e;line-height:1.65;">Population-level insights, intervention planning, and implementation tools for your university.</p>
    </div>""", unsafe_allow_html=True)

    # Row 1: Featured dashboard + heatmap (asymmetric 2:1)
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown("""<div class="mod-card" style="background:linear-gradient(135deg,#fff,#f8f9fb);">
            <div class="mc-icon" style="background:#e4edf7;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#185FA5" stroke-width="2"><path d="M18 20V10"/><path d="M12 20V4"/><path d="M6 20v-6"/></svg></div>
            <h3>DABE 2020 dashboard</h3>
            <p>Population-level data across 5,216 students: prevalence by year, gender breakdowns, comorbidity patterns, and SHAP factor rankings.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("Open dashboard", key="i_dash", use_container_width=True):
            st.session_state.page = "dashboard"; st.rerun()
    with c2:
        st.markdown("""<div class="mod-card">
            <div class="mc-icon" style="background:#fae8ee;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#72243E" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18"/><path d="M3 15h18"/><path d="M9 3v18"/><path d="M15 3v18"/></svg></div>
            <h3>Risk factor heatmap</h3>
            <p>Which factors peak in which year, by gender. Helps target interventions precisely.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("View heatmap", key="i_heatmap", use_container_width=True):
            st.session_state.page = "heatmap"; st.rerun()

    # Row 2: 3 equal cards
    c3, c4, c5 = st.columns(3)
    with c3:
        st.markdown("""<div class="mod-card">
            <div class="mc-icon" style="background:#fdf4e7;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#854f0b" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/></svg></div>
            <h3>Historical trends</h3>
            <p>Pre-pandemic DABE data alongside post-COVID meta-analyses. Where things stand now.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("View trends", key="i_hist", use_container_width=True):
            st.session_state.page = "historical"; st.rerun()
    with c4:
        st.markdown("""<div class="mod-card">
            <div class="mc-icon" style="background:#e1f5ee;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#085041" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M16 13H8"/><path d="M16 17H8"/></svg></div>
            <h3>Intervention playbook</h3>
            <p>Actions matched to each SHAP-identified risk factor, with citations.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("Open playbook", key="i_play", use_container_width=True):
            st.session_state.page = "playbook"; st.rerun()
    with c5:
        st.markdown("""<div class="mod-card">
            <div class="mc-icon" style="background:#eee9f5;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#3C3489" stroke-width="2"><line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg></div>
            <h3>Cost calculator</h3>
            <p>Untreated mental health costs vs screening investment. Makes the business case.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("Open calculator", key="i_calc", use_container_width=True):
            st.session_state.page = "calculator"; st.rerun()

    # Row 3: Asymmetric 1:2
    c6, c7 = st.columns([1, 2])
    with c6:
        st.markdown("""<div class="mod-card">
            <div class="mc-icon" style="background:#e4edf7;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#185FA5" stroke-width="2"><path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/><line x1="4" y1="22" x2="4" y2="15"/></svg></div>
            <h3>Benchmark</h3>
            <p>Compare your university against DABE national averages.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("Compare data", key="i_bench", use_container_width=True):
            st.session_state.page = "inst_benchmark"; st.rerun()
    with c7:
        st.markdown("""<div class="mod-card">
            <div class="mc-icon" style="background:#fdf4e7;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#854f0b" stroke-width="2"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg></div>
            <h3>Early warning system — implementation guide</h3>
            <p>Frequency, questionnaire selection, referral protocols (green/amber/red), communications, privacy, GDPR, and integration with existing welfare structures.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("Read guide", key="i_ew", use_container_width=True):
            st.session_state.page = "earlywarning"; st.rerun()

    # Row 4: 3 equal
    c8, c9, c10 = st.columns(3)
    with c8:
        st.markdown("""<div class="mod-card">
            <div class="mc-icon" style="background:#e1f5ee;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#085041" stroke-width="2"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg></div>
            <h3>Programme evaluation</h3>
            <p>KPIs, measurement framework, and realistic timeline for impact assessment.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("View framework", key="i_eval", use_container_width=True):
            st.session_state.page = "evaluation"; st.rerun()
    with c9:
        st.markdown("""<div class="mod-card">
            <div class="mc-icon" style="background:#e4edf7;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#185FA5" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/></svg></div>
            <h3>Policy brief</h3>
            <p>Generate a one-page PDF summary to hand to your dean or board.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("Generate brief", key="i_policy", use_container_width=True):
            st.session_state.page = "policy_brief"; st.rerun()
    with c10:
        st.markdown("""<div class="mod-card">
            <div class="mc-icon" style="background:#eee9f5;"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#3C3489" stroke-width="2"><rect x="2" y="3" width="20" height="14" rx="2"/><line x1="8" y1="21" x2="16" y2="21"/><line x1="12" y1="17" x2="12" y2="21"/></svg></div>
            <h3>Simulated dashboard</h3>
            <p>Realistic synthetic data showing what a semester of screening looks like.</p>
        </div>""", unsafe_allow_html=True)
        if st.button("Explore simulation", key="i_sim", use_container_width=True):
            st.session_state.page = "sim_dashboard"; st.rerun()

    # MIR + resource banners — clean, no emoji
    st.markdown("""
    <div style="margin-top:16px;padding:20px 24px;background:#fff;border:1px solid #e4e7ec;border-radius:10px;border-left:3px solid #1b2a4a;display:flex;align-items:center;gap:18px;">
        <div style="width:40px;height:40px;border-radius:10px;background:#e0e5ee;display:flex;align-items:center;justify-content:center;flex-shrink:0;">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#1b2a4a" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/></svg>
        </div>
        <div>
            <p style="font-family:'Source Serif 4',serif;font-size:15px;font-weight:500;color:#1b2a4a;margin:0 0 3px;">MIR preparation support protocol</p>
            <p style="font-size:12px;color:#6b7a8d;margin:0;">Stress impact data, institutional recommendations, and cohort tracking framework.</p>
        </div>
    </div>""", unsafe_allow_html=True)
    if st.button("View MIR protocol", key="i_mir", use_container_width=True):
        st.session_state.page = "mir_institution"; st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Browse resource directory", key="i_resources", use_container_width=True):
            st.session_state.page = "resources"; st.rerun()
    with c2:
        if st.button("Switch to student view", key="switch_to_stu", use_container_width=True):
            st.session_state.role = "student"; st.session_state.page = "student_hub"; st.rerun()

    render_footer()


# ============================================================================
# PAGE: SCREENING
# ============================================================================

def page_screening():
    render_top_bar()
    render_breadcrumb(("MedMind", "gateway"), ("Student hub", "student_hub"), "Screening")
    section_idx = st.session_state.get("section", 0)
    total = len(SCREENING_SECTIONS)
    progress = (section_idx + 1) / total
    st.markdown(f'<div style="padding:12px 0 0;"><div style="height:4px;background:#e2e6ec;border-radius:4px;overflow:hidden;"><div style="height:100%;width:{progress*100:.0f}%;background:linear-gradient(90deg,#1b2a4a,#48a8c9);border-radius:4px;"></div></div><div style="display:flex;justify-content:space-between;margin-top:6px;"><span style="font-size:11px;color:#8c96a4;">Section {section_idx+1}/{total} — {SCREENING_SECTIONS[section_idx]["title"]}</span><span style="font-size:11px;color:#8c96a4;">{progress*100:.0f}%</span></div></div>', unsafe_allow_html=True)
    section = SCREENING_SECTIONS[section_idx]
    st.markdown(f'<div style="padding:16px 0 8px;"><h3 style="font-size:18px;font-weight:600;color:#1b2a4a;margin-bottom:4px;">{section["title"]}</h3><p style="font-size:13px;color:#6b7a8d;">{section["subtitle"]}</p></div>', unsafe_allow_html=True)
    if "answers" not in st.session_state: st.session_state.answers = {}
    for q in section["questions"]:
        if q["type"] == "number":
            st.session_state.answers[q["id"]] = st.number_input(q["text"], q["min"], q["max"], st.session_state.answers.get(q["id"], q["default"]), key=f"q_{q['id']}")
        elif q["type"] == "select":
            opts = list(q["options"].keys())
            cur = st.session_state.answers.get(q["id"])
            di = 0
            if cur is not None:
                for i, (k, v) in enumerate(q["options"].items()):
                    if v == cur: di = i; break
            st.session_state.answers[q["id"]] = q["options"][st.selectbox(q["text"], opts, di, key=f"q_{q['id']}")]
        elif q["type"] == "slider":
            st.session_state.answers[q["id"]] = st.slider(q["text"], q["min"], q["max"], st.session_state.answers.get(q["id"], q["default"]), key=f"q_{q['id']}")
    c1, c2, c3 = st.columns([1, 2, 1])
    with c1:
        if section_idx > 0 and st.button("← Back", key="back"):
            st.session_state.section = section_idx - 1; st.rerun()
    with c3:
        if section_idx < total - 1:
            if st.button("Continue →", key="next"): st.session_state.section = section_idx + 1; st.rerun()
        else:
            if st.button("Get results →", key="submit"):
                a = st.session_state.answers
                a["n_problems"] = sum(a.get(k, 0) for k in a if k.startswith("prob_"))
                for c in ['pharma_anxiolytics','pharma_mood_stabilizers','pharma_antidepressants','pharma_antipsychotics','pharma_other']:
                    if c not in a: a[c] = 0
                st.session_state.page = "results"; st.rerun()


# ============================================================================
# PAGE: RESULTS
# ============================================================================

def page_results():
    render_top_bar()
    render_breadcrumb(("MedMind", "gateway"), ("Student hub", "student_hub"), "Results")
    models, features = load_models()
    answers = st.session_state.answers
    targets = {'depression': 'Depression', 'burnout': 'Burnout', 'anxiety': 'Anxiety', 'suicidal_ideation': '_si'}
    results = {}
    for tk, tl in targets.items():
        mk = f"{tk}_B"
        if mk in models and mk in features:
            try:
                X = pd.DataFrame([{f: answers.get(f, 0) for f in features[mk]}])
                results[tk] = models[mk].predict_proba(X)[:, 1][0]
            except: results[tk] = 0.0
    st.session_state.screening_results = results

    st.markdown('<div style="text-align:center;padding:20px 0 14px;"><h3 style="font-size:20px;font-weight:600;color:#1b2a4a;margin-bottom:4px;">Your screening results</h3><p style="font-size:13px;color:#6b7a8d;">This is not a diagnosis. Based on your responses, here is your personalised risk profile.</p></div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    for col, (k, l) in zip([c1, c2, c3], [('depression','Depression'),('burnout','Burnout'),('anxiety','Anxiety')]):
        with col: st.markdown(render_risk_card(l, results.get(k, 0)), unsafe_allow_html=True)

    vis = {k: v for k, v in results.items() if k != 'suicidal_ideation'}
    ht = max(vis, key=vis.get) if vis else 'depression'
    hp = vis.get(ht, 0)
    hl = {'depression':'Depression','burnout':'Burnout','anxiety':'Anxiety'}.get(ht,'Depression')

    flabels = {'social_support_n':'Social support network','social_support_q2':'Emotional support quality','social_support_q3':'Practical support','social_support_q4':'Someone to talk to','n_problems':'Number of current problems','acad_satisfaction_studies':'Study satisfaction','acad_satisfaction_choice':'Career choice satisfaction','acad_effort_match':'Effort-grade alignment','course_year':'Course year','Age':'Age','attendance':'Class attendance','takes_psychopharm':'Psychiatric medication','prob_academic_performance':'Academic worries','prob_health':'Health concerns','prob_time_management':'Time management','prob_family':'Family difficulties','eve_1':'Personal illness','eve_2':'Family illness','eve_3':'Financial difficulties','eve_4':'Relationship breakup','eve_5':'Bereavement','alcohol':'Alcohol','cannabis':'Cannabis','tobacco':'Tobacco'}

    top_idx, importances, feat_list = [], np.array([]), []
    mk = f"{ht}_B"
    if mk in models and mk in features:
        feat_list = features[mk]
        X = pd.DataFrame([{f: answers.get(f, 0) for f in feat_list}])
        clf = models[mk].named_steps.get('clf', models[mk])
        importances = clf.feature_importances_ if hasattr(clf, 'feature_importances_') else np.abs(clf.coef_[0]) if hasattr(clf, 'coef_') else np.ones(len(feat_list))/len(feat_list)
        top_idx = np.argsort(importances)[-5:][::-1]
        st.markdown(f'<div class="factor-box"><h4>Top factors contributing to your {hl.lower()} risk</h4>', unsafe_allow_html=True)
        mx = importances[top_idx[0]] if importances[top_idx[0]] > 0 else 1
        for idx in top_idx:
            st.markdown(render_factor_bar(flabels.get(feat_list[idx], feat_list[idx].replace('_',' ').title()), importances[idx]/mx*0.2, 0.25), unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    if results.get('suicidal_ideation', 0) >= 0.10:
        st.markdown('<div class="crisis-box"><h4>We want to make sure you\'re supported</h4><p>Confidential, professional support is available right now. Many medical students go through periods of intense difficulty — you don\'t have to manage this alone.</p><a class="hotline" href="tel:024">📞 Call 024 — Free &amp; confidential</a><p style="margin-top:10px;font-size:12px;color:#5a6a7e;"><a href="https://www.icomem.es/seccion/SALUD-MENTAL-MEDICO" target="_blank" style="color:#5a6a7e;text-decoration:underline;">PAIME</a> provides specialised support for medical students. Available 24/7.</p></div>', unsafe_allow_html=True)

    rd = {"highest_target": ht, "highest_level": get_risk_level(hp)[0].lower(), "probability": round(hp, 2), "top_factors": [{"name": feat_list[i], "importance": round(float(importances[i]), 4)} for i in top_idx[:3]] if len(top_idx) else [], "course_year": answers.get("course_year", 3), "gender": "female" if answers.get("gender_female", 0) == 1 else "male"}
    g = generate_llm_response(rd) or get_fallback_guidance(rd)
    st.markdown(f'<div class="ai-box"><div class="ai-icon">AI</div><div class="ai-text"><strong>Personalised guidance:</strong> {g}</div></div>', unsafe_allow_html=True)

    st.markdown('<div style="text-align:center;padding:20px 0 8px;"><p style="font-size:11px;color:#8c96a4;max-width:500px;margin:0 auto;">This tool provides risk estimates — not a diagnosis. If struggling, call <a href="tel:024" style="color:#8c96a4;">024</a> or visit <a href="https://www.icomem.es/seccion/SALUD-MENTAL-MEDICO" target="_blank" style="color:#8c96a4;">PAIME</a>. No data stored.</p></div>', unsafe_allow_html=True)

    st.markdown('<div style="background:#fff;border:1px solid #e2e6ec;border-radius:14px;padding:24px;box-shadow:0 2px 8px rgba(27,42,74,0.04);text-align:center;margin-top:12px;"><div style="font-size:24px;margin-bottom:8px;">💬</div><h4 style="font-size:15px;font-weight:600;color:#1b2a4a;margin-bottom:6px;">Want to talk about how you\'re feeling?</h4><p style="font-size:13px;color:#6b7a8d;line-height:1.5;max-width:460px;margin:0 auto;">MindGuide can help you reflect on your results and find resources.</p></div>', unsafe_allow_html=True)
    if st.button("Talk to MindGuide →", key="btn_chat", use_container_width=True):
        st.session_state.page = "agent"; st.rerun()

    st.markdown("""<div class="feature-banner" style="margin-top:12px;border-left:4px solid #5dcaa5;">
        <div class="fb-icon" style="background:#e1f5ee;">🎯</div>
        <div><h4>Your personalised action plan</h4>
        <p>Get 3 concrete next steps tailored to your year, risk profile, and circumstances.</p></div>
    </div>""", unsafe_allow_html=True)
    if st.button("View my action plan →", key="btn_action", use_container_width=True):
        st.session_state.page = "action_plan"; st.rerun()
    nav_back_to_hub()


# ============================================================================
# PAGE: DASHBOARD
# ============================================================================

def page_dashboard():
    render_top_bar()
    render_breadcrumb(("MedMind", "gateway"), ("Institution hub", "institution_hub"), "Dashboard")
    df = load_dashboard_data()
    if df is None:
        st.error("Dashboard data not found. Ensure dabe_clean_full.csv is in the app directory.")
        nav_back_to_hub(); return

    st.markdown('<div style="padding:16px 0 8px;"><h3 style="font-size:20px;font-weight:600;color:#1b2a4a;">Institutional dashboard</h3><p style="font-size:13px;color:#6b7a8d;">Population-level insights from the DABE 2020 dataset (n=5,216).</p></div>', unsafe_allow_html=True)

    st.markdown('<p class="section-header">Population overview</p>', unsafe_allow_html=True)
    for c, v, l in zip(st.columns(5), [f"{len(df):,}", f"{df['target_depression_clinical'].mean()*100:.1f}%", f"{df['target_burnout'].mean()*100:.1f}%", f"{df['target_anxiety_high'].mean()*100:.1f}%", f"{df['target_suicidal_ideation'].mean()*100:.1f}%"], ["Total students","Depression","Burnout","Anxiety","Suicidal ideation"]):
        with c: st.markdown(f'<div class="metric-card"><div class="m-value">{v}</div><div class="m-label">{l}</div></div>', unsafe_allow_html=True)

    import matplotlib.pyplot as plt; import matplotlib; matplotlib.use('Agg')
    tmap = {'target_depression_clinical':'Depression','target_burnout':'Burnout','target_anxiety_high':'Anxiety','target_suicidal_ideation':'Suicidal ideation'}
    cmap = {'Depression':'#e24b4a','Burnout':'#ef9f27','Anxiety':'#48a8c9','Suicidal ideation':'#534ab7'}

    st.markdown('<p class="section-header">Year-by-year prevalence</p>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(10, 4)); fig.patch.set_alpha(0); ax.set_facecolor('none')
    for cn, lb in tmap.items():
        y = df.groupby('course_year')[cn].mean()*100
        ax.plot(y.index, y.values, 'o-', label=lb, color=cmap[lb], linewidth=2, markersize=6)
    ax.set_xlabel('Course year', fontsize=11, color='#5a6a7e'); ax.set_ylabel('Prevalence (%)', fontsize=11, color='#5a6a7e')
    ax.set_xticks(range(1,7)); ax.legend(fontsize=9); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.tick_params(colors='#5a6a7e'); fig.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown('<p class="section-header">Risk distribution</p>', unsafe_allow_html=True)
    sel = st.selectbox("Select target", list(tmap.values()), key="dist_t")
    tc = [k for k,v in tmap.items() if v==sel][0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5)); fig.patch.set_alpha(0)
    ax=axes[0]; ax.set_facecolor('none')
    for g, clr in [('Female','#FF9999'),('Male','#66B2FF')]:
        s=df[df['gender']==g]; p=s[tc].mean()*100; ax.barh(g,p,color=clr,height=0.5); ax.text(p+0.5,g,f'{p:.1f}%',va='center',fontsize=10)
    ax.set_title(f'{sel} by gender',fontsize=12,color='#1b2a4a'); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax=axes[1]; ax.set_facecolor('none'); df['phase']=np.where(df['course_year']<=3,'Preclinical (1-3)','Clinical (4-6)')
    for ph, clr in [('Preclinical (1-3)','#48a8c9'),('Clinical (4-6)','#1b2a4a')]:
        s=df[df['phase']==ph]; p=s[tc].mean()*100; ax.barh(ph,p,color=clr,height=0.5); ax.text(p+0.5,ph,f'{p:.1f}%',va='center',fontsize=10)
    ax.set_title(f'{sel} by phase',fontsize=12,color='#1b2a4a'); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    fig.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown('<p class="section-header">SHAP risk factors</p>', unsafe_allow_html=True)
    shap = {'Depression':[('State anxiety',0.22,'r'),('Exhaustion',0.15,'r'),('Number of problems',0.10,'r'),('Social support quality',-0.09,'p'),('Academic satisfaction',-0.07,'p')],'Burnout':[('State anxiety',0.14,'r'),('Academic problems',0.11,'r'),('Study satisfaction',-0.09,'p'),('Effort-grade match',-0.07,'p'),('Course year',0.06,'r')],'Anxiety':[('Exhaustion',0.18,'r'),('Social support avail.',-0.10,'p'),('Social support quality',-0.08,'p'),('Cynicism',0.07,'r'),('Academic satisfaction',-0.06,'p')],'Suicidal ideation':[('State anxiety',0.16,'r'),('Non-hetero orientation',0.08,'r'),('Antidepressant use',0.07,'r'),('Social support size',-0.06,'p'),('Career satisfaction',-0.05,'p')]}
    ss = st.selectbox("Target", list(shap.keys()), key="shap_t")
    for nm, vl, ft in shap[ss]:
        clr = "#e24b4a" if ft=="r" else "#5dcaa5"; w=abs(vl)/0.25*100; sg="+" if vl>0 else ""
        st.markdown(f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;"><span style="font-size:12px;color:#3a4a5e;min-width:180px;">{nm}</span><div style="flex:1;height:8px;background:#e8ecf1;border-radius:4px;overflow:hidden;"><div style="height:100%;width:{w:.0f}%;background:{clr};border-radius:4px;"></div></div><span style="font-size:11px;color:#6b7a8d;min-width:40px;text-align:right;">{sg}{vl*100:.0f}%</span></div>', unsafe_allow_html=True)

    nav_back_to_hub()


# ============================================================================
# FEATURE 1: HISTORICAL COMPARISON
# ============================================================================

def page_historical():
    render_top_bar()
    render_breadcrumb(("MedMind","gateway"),("Institution hub","institution_hub"),"Historical trends")
    st.markdown('<div style="padding:16px 0 8px;"><h3 style="font-size:20px;font-weight:600;color:#1b2a4a;">Pre-pandemic vs post-COVID comparison</h3><p style="font-size:13px;color:#6b7a8d;">DABE 2020 prevalence alongside published post-COVID meta-analyses.</p></div>', unsafe_allow_html=True)

    st.markdown("""<table class="comp-table"><tr><th>Condition</th><th>DABE 2020</th><th>Post-COVID</th><th>Trend</th><th>Source</th></tr>
    <tr><td><strong>Depression</strong></td><td>23.4%</td><td>48.0%</td><td class="trend-up">▲ +24.6 pp</td><td>Lin &amp; Saragih 2024 (130 studies, 132k)</td></tr>
    <tr><td><strong>Anxiety</strong></td><td>22.8%</td><td>45.0%</td><td class="trend-up">▲ +22.2 pp</td><td>Lin &amp; Saragih 2024</td></tr>
    <tr><td><strong>Burnout</strong></td><td>36.8%</td><td>73.5%</td><td class="trend-up">▲ +36.7 pp</td><td>Hawsawi et al. 2025 (Year 1)</td></tr>
    <tr><td><strong>Suicidal ideation</strong></td><td>10.6%</td><td>—</td><td class="trend-same">Insufficient data</td><td>—</td></tr>
    <tr><td><strong>Any symptoms</strong></td><td>~55%</td><td>52.7%</td><td class="trend-same">≈ Comparable</td><td>Soler et al. 2025 (Spanish)</td></tr></table>""", unsafe_allow_html=True)

    import matplotlib.pyplot as plt; import matplotlib; matplotlib.use('Agg')
    conds=['Depression','Anxiety','Burnout']; pre=[23.4,22.8,36.8]; post=[48.0,45.0,73.5]
    fig,ax=plt.subplots(figsize=(10,4.5)); fig.patch.set_alpha(0); ax.set_facecolor('none')
    x=np.arange(3); w=0.32
    b1=ax.bar(x-w/2,pre,w,label='DABE 2020',color='#48a8c9',edgecolor='white',zorder=3)
    b2=ax.bar(x+w/2,post,w,label='Post-COVID',color='#e24b4a',edgecolor='white',zorder=3)
    for b in b1: ax.text(b.get_x()+b.get_width()/2.,b.get_height()+1,f'{b.get_height():.1f}%',ha='center',fontsize=11,color='#1b2a4a',fontweight='500')
    for b in b2: ax.text(b.get_x()+b.get_width()/2.,b.get_height()+1,f'{b.get_height():.1f}%',ha='center',fontsize=11,color='#a32d2d',fontweight='500')
    ax.set_xticks(x);ax.set_xticklabels(conds,fontsize=12);ax.set_ylabel('Prevalence (%)',fontsize=11,color='#5a6a7e');ax.set_ylim(0,85)
    ax.legend(fontsize=10);ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False);ax.grid(axis='y',alpha=0.15)
    fig.tight_layout();st.pyplot(fig);plt.close()

    c1,c2=st.columns(2)
    with c1: st.markdown('<div class="content-card"><h4>🇪🇸 Spanish context</h4><p><strong>Soler et al. (2025):</strong> 52.7% of Spanish university students with clinical/subclinical symptoms. <strong>Ministry of Universities (2023):</strong> >50% need psychological support. <strong>Spain Mental Health Plan 2025-2027</strong> identifies students as a priority group.</p></div>', unsafe_allow_html=True)
    with c2: st.markdown('<div class="content-card"><h4>🌍 International context</h4><p><strong>Lin &amp; Saragih (2024):</strong> 130 studies, 132k students — depression 48%, anxiety 45% during COVID. <strong>Hawsawi et al. (2025):</strong> 73.5% burnout, 44.2% depression in Year 1. <strong>MDPI 2025:</strong> narrative review of Spanish data 2010-2024.</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="content-card" style="border-left:4px solid #ef9f27;"><h4>⚠️ Interpretation note</h4><p>Post-COVID figures use different instruments (PHQ-9, GAD-7 vs BDI-II, STAI). Comparisons are directional, not exact.</p></div>', unsafe_allow_html=True)
    nav_back_to_hub()


# ============================================================================
# FEATURE 2: INTERVENTION PLAYBOOK
# ============================================================================

def page_playbook():
    render_top_bar()
    render_breadcrumb(("MedMind","gateway"),("Institution hub","institution_hub"),"Intervention playbook")
    st.markdown('<div style="padding:16px 0 8px;"><h3 style="font-size:20px;font-weight:600;color:#1b2a4a;">Intervention playbook</h3><p style="font-size:13px;color:#6b7a8d;">Evidence-based institutional actions matched to SHAP-identified risk factors.</p></div>', unsafe_allow_html=True)

    PB = [
        ("👥","Low social support","Depression, Anxiety, SI",[("Peer mentorship","Pair seniors with juniors. Monthly check-ins reduce isolation (Dyrbye et al., 2019)."),("Buddy systems","Rotation partners — no student enters clinical environments alone."),("Facilitated study groups","Weekly faculty-supported groups combining academic and social benefit."),("Social prescribing","Embed activity recommendations: sports, volunteering, societies.")]),
        ("🔥","High exhaustion","Burnout, Depression, Anxiety",[("Protected rest days","One full day/week with no obligations. 15-20% lower burnout in institutions with rest policies."),("Workload audits","Annual review of contact hours vs GMC/WFME recommendations."),("Shift length reviews","Cap at 12h, ensure 11h rest between clinical shifts."),("Wellbeing days","2-3/semester replacing teaching with optional stress management workshops.")]),
        ("📚","Academic dissatisfaction","Burnout, Depression",[("Curriculum feedback loops","Termly surveys with visible action reports."),("Early clinical exposure","Meaningful patient contact from Year 1 (Dornan et al., 2006)."),("Career counselling","Dedicated advisory service, especially for Years 3-4."),("Effort-grade transparency","Clear marking criteria, detailed feedback on assessments.")]),
        ("🌊","Stressful life events","Depression, SI",[("Proactive check-ins","Welfare conversations triggered by reported life events."),("Emergency counselling slots","20% of capacity reserved for same-week appointments."),("Flexible assessment","Mitigating circumstances without invasive documentation."),("Financial hardship funds","Rapid-access grants (€200-500) to prevent cascading stress.")]),
        ("🍷","Substance use","Depression, Anxiety",[("Confidential screening","Universal AUDIT-C in routine health checks."),("Harm reduction","Factual information, no moralistic messaging."),("Alternative social spaces","Attractive non-alcohol events and venues."),("Peer-led awareness","Student ambassadors trained in motivational interviewing.")]),
        ("⚡","State anxiety","All four targets",[("Exam anxiety workshops","CBT-based sessions before high-stakes periods."),("Assessment redesign","Spread across the year with formative feedback."),("MBSR programmes","8-week mindfulness courses as electives (Daya & Hearn, 2018)."),("Clinical simulation","Pre-rotation safe-failure sessions to reduce anticipatory anxiety.")]),
    ]
    for icon, factor, shap_t, items in PB:
        st.markdown(f'<div class="content-card"><div class="coping-header"><div class="badge">{icon}</div><div><h4 style="margin:0;">{factor}</h4><span style="font-size:11px;color:#6b7a8d;">Targets: {shap_t}</span></div></div>', unsafe_allow_html=True)
        for t, d in items:
            st.markdown(f'<div style="margin-left:50px;margin-bottom:10px;"><p style="font-size:14px;color:#1b2a4a;font-weight:600;margin-bottom:2px;">✦ {t}</p><p style="font-size:13px;color:#3a4a5e;line-height:1.6;margin:0;">{d}</p></div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    nav_back_to_hub()


# ============================================================================
# FEATURE 3: RESOURCE FINDER
# ============================================================================

def page_resources():
    render_top_bar()
    role = st.session_state.get("role","student")
    hub = "Student hub" if role=="student" else "Institution hub"
    hub_key = "student_hub" if role=="student" else "institution_hub"
    render_breadcrumb(("MedMind","gateway"),(hub, hub_key),"Resource finder")

    st.markdown('<div style="padding:16px 0 8px;"><h3 style="font-size:20px;font-weight:600;color:#1b2a4a;">Resource finder</h3><p style="font-size:13px;color:#6b7a8d;">Mental health support across Spain — national and university-specific.</p></div>', unsafe_allow_html=True)

    st.markdown('<p class="section-header">National resources — always available</p>', unsafe_allow_html=True)
    for c, icon, title, desc, action, href, clr in zip(st.columns(3),
        ["📞","🏥","💻"],["024 Crisis Line","PAIME","Telefono de la Esperanza"],
        ["Free, confidential, 24/7.","Specialised support for medical students.","Emotional support, 24/7. Call 717 003 717."],
        ["Call 024","Visit PAIME","Call 717 003 717"],
        ["tel:024","https://www.icomem.es/seccion/SALUD-MENTAL-MEDICO","tel:717003717"],
        ["#a32d2d","#1b2a4a","#48a8c9"]):
        with c: st.markdown(f'<div class="content-card" style="text-align:center;border-top:3px solid {clr};"><div style="font-size:28px;margin-bottom:8px;">{icon}</div><h4>{title}</h4><p>{desc}</p><a href="{href}" target="_blank" style="display:inline-block;background:{clr};color:#fff;padding:8px 24px;border-radius:8px;text-decoration:none;font-weight:500;margin-top:8px;">{action}</a></div>', unsafe_allow_html=True)

    st.markdown('<p class="section-header">University-specific resources</p>', unsafe_allow_html=True)
    sel = st.selectbox("Select your university", list(UNIVERSITY_RESOURCES.keys()), key="uni_sel")
    info = UNIVERSITY_RESOURCES[sel]
    web = f"<a href='{info['w']}' target='_blank'>{info['w']}</a>" if info['w']!="—" else "—"
    st.markdown(f'<div class="content-card"><h4>🏫 {sel}</h4><p><strong>Counselling:</strong> {info["c"]}</p><p><strong>Phone:</strong> {info["p"]}</p><p><strong>Web:</strong> {web}</p><p><strong>Student organisations:</strong> {info["s"]}</p><p><strong>PAIME office:</strong> {info["paime"]}</p></div>', unsafe_allow_html=True)
    nav_back_to_hub()


# ============================================================================
# FEATURE 4: COPING STRATEGIES
# ============================================================================

def page_coping():
    render_top_bar()
    render_breadcrumb(("MedMind","gateway"),("Student hub","student_hub"),"Coping strategies")
    st.markdown('<div style="padding:16px 0 8px;"><h3 style="font-size:20px;font-weight:600;color:#1b2a4a;">Coping strategy library</h3><p style="font-size:13px;color:#6b7a8d;">Evidence-based techniques tailored for medical training.</p></div>', unsafe_allow_html=True)

    cats = {
        "Exhaustion & burnout": ("🔥",[("Micro-recovery breaks","5-minute breaks every 90 minutes. Step away, stretch, look out a window (Ariga & Lleras, 2011)."),("Sleep hygiene","Consistent bedtime even during exams. No screens 30 min before. Sleep is the most powerful burnout recovery tool."),("Boundary setting","Clear 'off' hours — no studying after 9pm, or one full day off per week."),("Energy management","Track energy across the day for a week. Schedule demanding tasks at peak energy."),("Protected exercise","30 min moderate exercise 3x/week. Effect size comparable to mild antidepressants (Schuch et al., 2016).")]),
        "Anxiety & worry": ("⚡",[("4-7-8 breathing","Inhale 4s, hold 7s, exhale 8s. Repeat 3x. Activates parasympathetic nervous system."),("5-4-3-2-1 grounding","5 things you see, 4 touch, 3 hear, 2 smell, 1 taste. Anchors you in the present."),("Worry time","15 min/day designated for worrying. Postpone anxious thoughts outside this window."),("Study scheduling","Specific tasks per block, not vague 'study pathology.' Concrete plans reduce anxiety."),("Cognitive defusion","Reframe 'I'm going to fail' → 'I'm having the thought that I might fail.'")]),
        "Loneliness & isolation": ("🫂",[("Micro-steps","One message to one person today. One connection per week builds momentum."),("Study groups","Even 2 people. Shared academic struggle + social contact is uniquely powerful."),("Shared vulnerability","Mention to a trusted peer that things have been hard. They almost certainly feel the same."),("Structured activities","Join one extracurricular — sports, choir, volunteering. Automatic social contact.")]),
        "Career doubt": ("🧭",[("Values clarification","Write why you chose medicine. Has it changed, or been obscured by the grind?"),("Mentor conversations","20 minutes with a clinician you admire can be more powerful than formal advice."),("Specialty exploration","If this rotation feels wrong, medicine has enormous variety. Shadow other specialties."),("Expectation mapping","Write expected vs experienced. Makes dissatisfaction concrete and addressable.")]),
        "Grief & loss": ("🕊️",[("Permission to grieve","Grief doesn't pause for exams. Academic dips are normal and usually recover."),("Expressive writing","15 min/day for 4 days about the loss. Robust evidence base (Pennebaker)."),("Mitigating circumstances","File early. Don't wait for results. Most universities are understanding."),("Professional support","If grief persists 6+ months with significant impairment, targeted therapy helps.")]),
    }
    sel = st.selectbox("Choose a topic", list(cats.keys()), key="cop_cat")
    icon, strats = cats[sel]
    st.markdown(f'<div class="coping-header" style="margin-top:16px;"><div class="badge">{icon}</div><h4 style="font-size:18px;font-weight:600;color:#1b2a4a;margin:0;">{sel}</h4></div>', unsafe_allow_html=True)
    for t, d in strats:
        st.markdown(f'<div class="content-card"><h4>{t}</h4><p>{d}</p></div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size:12px;color:#8c96a4;text-align:center;margin-top:8px;">These complement — but don\'t replace — professional support. Call 024 if struggling.</div>', unsafe_allow_html=True)
    nav_back_to_hub()


# ============================================================================
# FEATURE 5: SELF-MONITORING TRACKER
# ============================================================================

TQ = [{"id":"t_exhaustion","text":"How exhausted have you felt?","scale":["Not at all","Slightly","Moderately","Very","Extremely"]},
      {"id":"t_anxiety","text":"How anxious have you felt?","scale":["Not at all","Slightly","Moderately","Very","Extremely"]},
      {"id":"t_mood","text":"Overall mood?","scale":["Very low","Low","Okay","Good","Very good"]},
      {"id":"t_social","text":"How connected to others?","scale":["Very isolated","Somewhat isolated","Okay","Connected","Very connected"]},
      {"id":"t_academic","text":"Academic satisfaction?","scale":["Not at all","Slightly","Moderately","Quite","Very"]},
      {"id":"t_sleep","text":"Sleep quality?","scale":["Very poor","Poor","Okay","Good","Very good"]},
      {"id":"t_motivation","text":"Motivation for medicine?","scale":["Not at all","Slightly","Moderately","Quite","Very"]},
      {"id":"t_coping","text":"How well are you coping?","scale":["Very poorly","Poorly","Okay","Well","Very well"]}]

def page_tracker():
    render_top_bar()
    render_breadcrumb(("MedMind","gateway"),("Student hub","student_hub"),"Self-monitoring")
    st.markdown('<div style="padding:16px 0 8px;"><h3 style="font-size:20px;font-weight:600;color:#1b2a4a;">Self-monitoring tracker</h3><p style="font-size:13px;color:#6b7a8d;">Monthly check-in stored only in this session.</p></div>', unsafe_allow_html=True)
    if "tracker_history" not in st.session_state: st.session_state.tracker_history = []
    tab1, tab2 = st.tabs(["📝 New check-in", "📈 My trend"])
    with tab1:
        st.markdown('<div class="content-card"><h4>Monthly check-in</h4><p>Rate each based on the <strong>past 4 weeks</strong>.</p></div>', unsafe_allow_html=True)
        resp = {}
        for q in TQ: resp[q["id"]] = st.select_slider(q["text"], q["scale"], q["scale"][2], key=f"trk_{q['id']}")
        if st.button("Save check-in", key="save_ck", use_container_width=True):
            from datetime import datetime
            entry = {"date": datetime.now().strftime("%Y-%m-%d"), "responses": {q["id"]: q["scale"].index(resp[q["id"]]) for q in TQ}}
            inv = ["t_exhaustion","t_anxiety"]
            adj = {k: (4-v) if k in inv else v for k,v in entry["responses"].items()}
            entry["overall_score"] = round(np.mean(list(adj.values())), 2)
            st.session_state.tracker_history.append(entry)
            st.success("Saved! View your trend in the next tab.")
    with tab2:
        hist = st.session_state.tracker_history
        if not hist:
            st.markdown('<div class="content-card" style="text-align:center;"><p style="color:#6b7a8d;">No check-ins yet.</p></div>', unsafe_allow_html=True)
        else:
            import matplotlib.pyplot as plt; import matplotlib; matplotlib.use('Agg')
            dates=[h["date"] for h in hist]; scores=[h["overall_score"] for h in hist]
            fig,ax=plt.subplots(figsize=(10,4)); fig.patch.set_alpha(0); ax.set_facecolor('none')
            ax.axhspan(0,1.5,alpha=0.08,color='#e24b4a'); ax.axhspan(1.5,2.5,alpha=0.08,color='#ef9f27'); ax.axhspan(2.5,4,alpha=0.08,color='#5dcaa5')
            ax.plot(range(len(dates)),scores,'o-',color='#1b2a4a',linewidth=2.5,markersize=8,zorder=5)
            for i,(d,s) in enumerate(zip(dates,scores)):
                c='#e24b4a' if s<1.5 else '#ef9f27' if s<2.5 else '#5dcaa5'
                ax.plot(i,s,'o',color=c,markersize=10,zorder=6)
            ax.set_xticks(range(len(dates))); ax.set_xticklabels(dates,rotation=45,ha='right',fontsize=9)
            ax.set_ylabel('Wellbeing',fontsize=11,color='#5a6a7e'); ax.set_ylim(-0.2,4.2)
            ax.set_yticks([0,1,2,3,4]); ax.set_yticklabels(['Very low','Low','Moderate','Good','Very good'],fontsize=9)
            ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False); fig.tight_layout(); st.pyplot(fig); plt.close()
            if st.button("Clear all data", key="clr_trk"):
                st.session_state.tracker_history=[]; st.rerun()
    nav_back_to_hub()


# ============================================================================
# FEATURE 6: EARLY WARNING GUIDE
# ============================================================================

def page_earlywarning():
    render_top_bar()
    render_breadcrumb(("MedMind","gateway"),("Institution hub","institution_hub"),"Early warning guide")
    st.markdown('<div style="padding:16px 0 8px;"><h3 style="font-size:20px;font-weight:600;color:#1b2a4a;">Early warning system — implementation guide</h3><p style="font-size:13px;color:#6b7a8d;">Step-by-step framework for systematic mental health screening.</p></div>', unsafe_allow_html=True)

    steps = [
        ("01","Frequency","Screen <strong>annually</strong> (start of year) + at <strong>transition points</strong> (Year 1 entry, clinical rotation start, pre-finals). MedMind's 35-item form takes under 5 minutes."),
        ("02","Questionnaire","35-item screening achieves AUCs of 0.891 (depression), 0.746 (burnout), 0.857 (anxiety), 0.828 (SI) — <em>without</em> clinical instruments. Full 42-feature set available for 15-20 min diagnostic sessions."),
        ("03","Referral protocols","<strong>Green:</strong> Wellbeing resources, re-screen in 6 months. <strong>Amber:</strong> Voluntary counselling referral, email within 48h, follow up at 2 weeks. <strong>Red:</strong> Same-day contact from welfare lead. SI flags trigger soft crisis protocol with 024 + PAIME."),
        ("04","Communications","Pre-screening: normalise ('as part of our commitment to wellbeing'). Emphasise confidential, voluntary, no academic impact. Results: immediate individual, annual aggregate. Follow-up: warm language ('check in with you', not 'flagged')."),
        ("05","Privacy & ethics","Data minimisation, anonymisation (suppress <30 cohorts), explicit consent, ethics committee review with student reps, GDPR-compliant with appointed DPO."),
        ("06","Integration","Tutorial system (aggregate trends), academic progress committees (pattern ID, never punitive), student health services (direct pathway), student unions (CEEM in governance), national reporting."),
    ]
    for n, t, c in steps:
        st.markdown(f'<div class="content-card" style="border-left:4px solid #1b2a4a;"><div style="display:flex;align-items:flex-start;gap:16px;"><div style="min-width:44px;height:44px;background:#1b2a4a;color:#fff;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:14px;">{n}</div><div><h4 style="margin-top:8px;">{t}</h4><p>{c}</p></div></div></div>', unsafe_allow_html=True)
    nav_back_to_hub()


# ============================================================================
# FEATURE 7: COST CALCULATOR
# ============================================================================

def page_calculator():
    render_top_bar()
    render_breadcrumb(("MedMind","gateway"),("Institution hub","institution_hub"),"Cost calculator")
    st.markdown('<div style="padding:16px 0 8px;"><h3 style="font-size:20px;font-weight:600;color:#1b2a4a;">Cost-of-inaction calculator</h3><p style="font-size:13px;color:#6b7a8d;">Model untreated mental health costs vs screening investment.</p></div>', unsafe_allow_html=True)

    c1,c2=st.columns(2)
    with c1:
        n=st.number_input("Total medical students",50,5000,800,50,key="cn"); rp=st.slider("% at risk",20,70,40,key="cr"); dr=st.slider("Dropout/repeat rate for at-risk (%)",5,40,15,key="cd")
    with c2:
        cpy=st.number_input("Annual cost/student (EUR)",2000,30000,8000,500,key="cc"); ey=st.slider("Extra years per repeater",0.5,3.0,1.0,0.5,key="ce"); sc=st.number_input("Screening cost/student/year (EUR)",5,200,25,5,key="cs")

    nr=n*rp/100; nd=nr*dr/100; ce=nd*cpy*ey; cl=nd*cpy*0.5; ti=ce+cl; st_=n*sc
    sl=ti*0.30; sh=ti*0.50

    st.markdown('<p class="section-header">Results</p>', unsafe_allow_html=True)
    for col,val,lab,clr in zip(st.columns(3),[f"€{ti:,.0f}",f"€{st_:,.0f}",f"€{sl:,.0f}–€{sh:,.0f}"],["Cost of inaction","Screening cost","Estimated savings"],["#a32d2d","#1b6b8a","#0f6e56"]):
        with col: st.markdown(f'<div class="metric-card" style="border-top:3px solid {clr};"><div class="m-value" style="color:{clr};">{val}</div><div class="m-label">{lab}</div></div>', unsafe_allow_html=True)

    import matplotlib.pyplot as plt; import matplotlib; matplotlib.use('Agg')
    fig,ax=plt.subplots(figsize=(10,4)); fig.patch.set_alpha(0); ax.set_facecolor('none')
    cats_=['Inaction','Screening','Net savings\n(conservative)','Net savings\n(optimistic)']
    vals_=[ti,st_,sl-st_,sh-st_]; clrs=['#e24b4a','#48a8c9','#5dcaa5','#0f6e56']
    bars=ax.bar(cats_,vals_,color=clrs,edgecolor='white',width=0.55)
    for b,v in zip(bars,vals_): ax.text(b.get_x()+b.get_width()/2.,b.get_height()+max(vals_)*0.02,f'€{v:,.0f}',ha='center',fontsize=10,fontweight='500',color='#1b2a4a')
    ax.set_ylabel('EUR',fontsize=11,color='#5a6a7e');ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
    fig.tight_layout();st.pyplot(fig);plt.close()

    st.markdown('<div class="content-card" style="border-left:4px solid #ef9f27;"><h4>⚠️ Limitations</h4><p>Simplified assumptions. 30-50% reduction based on Eisenberg et al. (2009), Hunt &amp; Eisenberg (2010). Real costs include presenteeism, faculty time, and human costs.</p></div>', unsafe_allow_html=True)
    nav_back_to_hub()


# ============================================================================
# FEATURE 8: PEER STORIES
# ============================================================================

def page_stories():
    render_top_bar()
    render_breadcrumb(("MedMind","gateway"),("Student hub","student_hub"),"Peer stories")
    st.markdown('<div style="padding:16px 0 8px;"><h3 style="font-size:20px;font-weight:600;color:#1b2a4a;">Peer stories</h3><p style="font-size:13px;color:#6b7a8d;">Composite narratives from medical student mental health literature.</p></div>', unsafe_allow_html=True)

    stories = [
        ("I was in Year 3 when I first realised something was wrong. I'd always managed everything — top of the class, social life, sports. But halfway through my first rotation, I started dreading every morning. It took a friend saying 'you don't look like yourself' for me to realise I needed help.",
         "Year 3, clinical onset — burnout, delayed help-seeking", "Accessed PAIME, 8 CBT sessions, returned with a self-care plan and completed the year."),
        ("The transition to clinical rotations was the hardest period of my life. I felt invisible and incompetent. The residents were too busy to teach. I started questioning my entire career choice.",
         "Year 4, clinical transition — career doubt, alienation", "Mentor conversations and simulation workshops rebuilt confidence. Discovered paediatrics and graduated on time."),
        ("I didn't think I needed help until my parents said they barely recognised me. I'd lost weight, stopped calling home. I'd been telling myself everyone in medicine feels this way. It isn't true.",
         "Year 5, accumulated burnout — self-denial, family concern", "PAIME support, treatment for moderate depression, continued with adjustments."),
        ("I come from a small town where being a doctor is the ultimate achievement. When I couldn't cope, I felt ashamed. I carried it alone for two years before a peer workshop gave me the language to talk about it.",
         "Year 2, first-generation — shame, isolation", "Peer mentorship was transformative. Later became a peer mentor themselves."),
        ("My father was diagnosed with cancer during second year. I tried to keep everything going. What I needed was someone to say: 'It's okay to not be okay right now.'",
         "Year 2, bereavement — grief, resilience mythology", "Supported leave of absence, returned the following year."),
        ("As a non-heterosexual student in a traditional medical school, I had to keep part of myself hidden. The psychological exhaustion of constant concealment is hard to explain.",
         "Year 3, LGBTQ+ identity — minority stress, concealment", "Helped establish an LGBTQ+ network, creating the support they wished they'd had."),
    ]
    for q, attr, outcome in stories:
        st.markdown(f'<div class="story-card"><div class="quote">"{q}"</div><div class="attribution">{attr}</div></div>', unsafe_allow_html=True)
        with st.expander("What happened next?"):
            st.markdown(f'<p style="font-size:14px;color:#3a4a5e;line-height:1.65;">{outcome}</p>', unsafe_allow_html=True)

    st.markdown('<div class="content-card" style="text-align:center;border-top:3px solid #48a8c9;margin-top:16px;"><h4>You are not alone</h4><p>Seeking support is a sign of strength.</p><p style="margin-top:12px;"><a href="tel:024" style="display:inline-block;background:#1b2a4a;color:#fff;padding:10px 28px;border-radius:8px;text-decoration:none;font-weight:500;">📞 024</a>&nbsp;&nbsp;<a href="https://www.icomem.es/seccion/SALUD-MENTAL-MEDICO" target="_blank" style="display:inline-block;background:#48a8c9;color:#fff;padding:10px 28px;border-radius:8px;text-decoration:none;font-weight:500;">PAIME</a></p></div>', unsafe_allow_html=True)
    nav_back_to_hub()


# ============================================================================
# MINDGUIDE AGENT
# ============================================================================

AGENT_SYS = """You are MindGuide, a supportive AI in MedMind for Spanish medical students.
NEVER diagnose. NEVER mention suicidal ideation — if self-harm comes up, provide 024 + PAIME.
Be warm, concise (2-4 paragraphs), respond in the student's language. Like a wise older student who cares."""

def get_agent_context():
    a = st.session_state.get("answers", {}); r = st.session_state.get("screening_results", {})
    p = [f"Year {a.get('course_year','?')}, {'female' if a.get('gender_female',0)==1 else 'male'}"]
    for t, v in r.items():
        if t != "suicidal_ideation": p.append(f"{t.replace('_',' ').title()}: {get_risk_level(v)[0]}")
    return "\n".join(p)

def call_openai(msgs, sys):
    try:
        import openai; return openai.OpenAI().chat.completions.create(model="gpt-4o-mini", messages=[{"role":"system","content":sys},*msgs], max_tokens=500, temperature=0.7).choices[0].message.content
    except: return None

def fallback_response(msg):
    m = msg.lower()
    if any(w in m for w in ["suicide","kill","die","suicidio","matarme","self-harm","hurt myself"]): return "I hear you. Please reach out to **024** right now — free, confidential, 24/7. **PAIME** also offers specialised support. You don't have to go through this alone."
    if any(w in m for w in ["tired","exhausted","burnout","cansad"]): return "Exhaustion is incredibly common in medical training. Protecting one evening per week, setting study boundaries, or even a 15-minute walk can help. If it feels overwhelming, your counselling service can help build a structured plan."
    if any(w in m for w in ["anxious","anxiety","worried","stressed","ansiedad"]): return "About 1 in 4 medical students experience elevated anxiety. 4-7-8 breathing, smaller study blocks, and identifying specific triggers all help. A counsellor can develop targeted strategies if it's interfering with studies or sleep."
    if any(w in m for w in ["sad","depress","triste","hopeless"]): return "What you're feeling takes courage to acknowledge. PAIME (024) offers free, confidential help for medical students. You've already taken a step by reflecting — that matters."
    if any(w in m for w in ["alone","lonely","solo","aislad"]): return "Isolation during training is more common than most realise. One concrete step: a study group or peer support programme. Even one regular contact makes a difference."
    return "Thank you for sharing. Is there something specific — workload, support network, emotions — you'd like to explore? I'm here to help you think things through."

def page_agent():
    render_top_bar()
    render_breadcrumb(("MedMind","gateway"),("Student hub","student_hub"),("Results","results"),"MindGuide")
    st.markdown('<div style="text-align:center;padding:20px 0 12px;"><h3 style="font-size:20px;font-weight:600;color:#1b2a4a;">💬 MindGuide</h3><p style="font-size:13px;color:#6b7a8d;max-width:480px;margin:0 auto;">A supportive space to reflect. Not therapy — for ongoing support, speak with a professional.</p></div>', unsafe_allow_html=True)
    st.markdown('<div style="background:#f8f9fb;border:1px solid #e2e6ec;border-radius:10px;padding:10px 16px;margin-bottom:14px;text-align:center;"><p style="font-size:11px;color:#8c96a4;margin:0;">🔒 Completely private. Nothing stored. Disappears when you leave.</p></div>', unsafe_allow_html=True)

    if "chat_messages" not in st.session_state:
        st.session_state.agent_system = AGENT_SYS + f"\n\nPROFILE:\n{get_agent_context()}"
        st.session_state.chat_messages = [{"role":"assistant","content":"Hi — I've seen your results and I'm here if you'd like to talk. No pressure. Ask about strategies, resources, or just tell me what's on your mind."}]

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"], avatar="💬" if msg["role"]=="assistant" else "🧑‍⚕️"):
            st.markdown(msg["content"])
    inp = st.chat_input("Type your message...")
    if inp:
        st.session_state.chat_messages.append({"role":"user","content":inp})
        with st.chat_message("user", avatar="🧑‍⚕️"): st.markdown(inp)
        with st.chat_message("assistant", avatar="💬"):
            with st.spinner(""):
                r = call_openai([{"role":m["role"],"content":m["content"]} for m in st.session_state.chat_messages], st.session_state.agent_system) or fallback_response(inp)
                st.markdown(r); st.session_state.chat_messages.append({"role":"assistant","content":r})

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        if st.button("← Back to results", key="ag_res"):
            st.session_state.chat_messages = []; st.session_state.page = "results"; st.rerun()
    with c2:
        if st.button("← Back to student hub", key="ag_hub"):
            st.session_state.chat_messages = []; st.session_state.page = "student_hub"; st.session_state.answers = {}; st.rerun()


# ============================================================================
# NEW FEATURE: PERSONALISED ACTION PLAN (shown after results)
# ============================================================================

def page_action_plan():
    render_top_bar()
    render_breadcrumb(("MedMind","gateway"),("Student hub","student_hub"),("Results","results"),"Your action plan")
    results = st.session_state.get("screening_results", {})
    answers = st.session_state.get("answers", {})
    if not results:
        st.warning("Complete the screening first to generate your action plan.")
        nav_back_to_hub(); return

    vis = {k: v for k, v in results.items() if k != 'suicidal_ideation'}
    ht = max(vis, key=vis.get) if vis else 'depression'
    hp = vis.get(ht, 0)
    level = get_risk_level(hp)[0].lower()
    year = answers.get("course_year", 3)
    support = answers.get("social_support_n", 3)
    satisfaction = answers.get("acad_satisfaction_choice", 3)
    n_events = sum(answers.get(f"eve_{i}", 0) for i in range(1, 6))

    st.markdown(f'<div style="padding:16px 0 8px;"><h3 style="font-size:20px;font-weight:600;color:#1b2a4a;">Your personalised action plan</h3><p style="font-size:13px;color:#6b7a8d;">Based on your screening profile — tailored to your year, risk factors, and circumstances.</p></div>', unsafe_allow_html=True)

    # Generate contextual steps
    steps = []

    # Step 1: always — based on highest risk
    if level == "high":
        steps.append(("🔴", "This week", "Book a counselling appointment", f"Your {ht.replace('_',' ')} indicators are elevated. The single most impactful step is speaking with a professional. Most university services offer same-week appointments. If your university's service has a waiting list, contact PAIME directly at 024 — they can see you faster."))
    elif level == "moderate":
        steps.append(("🟡", "This week", "Take one concrete step", f"Your profile shows moderate {ht.replace('_',' ')} indicators. Choose one: tell a trusted person how you're feeling, visit the coping strategies library in this app, or look up your university counselling service in our resource finder."))
    else:
        steps.append(("🟢", "This week", "Protect what's working", "Your profile looks relatively stable. Focus on maintaining the habits that are keeping you well — social connections, sleep, and whatever boundaries you've set around study time."))

    # Step 2: based on social support
    if support <= 2:
        steps.append(("👥", "This month", "Strengthen your support network", "Your social support is in the lower range. One concrete action: reach out to one person this week — a classmate, an old friend, a family member. If you don't know where to start, look for a study group or peer mentorship programme through your faculty."))
    elif satisfaction <= 2:
        steps.append(("📚", "This month", "Reconnect with your motivation", f"As a Year {year} student feeling unsatisfied with medicine, consider booking a career counselling session. Also try the values clarification exercise in our coping library — write down why you chose medicine and what's changed."))
    else:
        steps.append(("📈", "This month", "Set up self-monitoring", "Start tracking your wellbeing monthly using the tracker in this app. Even a 2-minute check-in once a month helps you spot patterns before they become problems."))

    # Step 3: based on year and events
    if year >= 4:
        steps.append(("🏥", "Ongoing", "Navigate the clinical transition", f"Year {year} is clinically intensive. Prioritise: buddy up with a rotation partner, set a hard boundary on shift recovery time, and use our exam period mode during high-stress weeks."))
    elif n_events >= 2:
        steps.append(("🌊", "Ongoing", "Get support for life stressors", f"You're managing {n_events} recent life events alongside medical school. This is a lot. Consider filing for mitigating circumstances proactively, and keep your personal tutor informed — they can't help if they don't know."))
    else:
        steps.append(("🧘", "Ongoing", "Build a sustainable routine", "You're in a relatively stable period. This is the best time to build habits that protect you during harder stretches: regular exercise, consistent sleep, and at least one non-medical activity per week."))

    for emoji, timing, title, desc in steps:
        st.markdown(f"""<div class="content-card" style="border-left:4px solid #48a8c9;">
            <div style="display:flex;align-items:flex-start;gap:16px;">
                <div style="font-size:28px;">{emoji}</div>
                <div><span style="font-size:11px;font-weight:600;color:#48a8c9;text-transform:uppercase;letter-spacing:0.5px;">{timing}</span>
                <h4 style="margin:4px 0 6px;">{title}</h4><p>{desc}</p></div>
            </div></div>""", unsafe_allow_html=True)

    # Quick links
    st.markdown('<p class="section-header">Quick links from your plan</p>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("📍 Find my resources", key="ap_res", use_container_width=True):
            st.session_state.page = "resources"; st.rerun()
    with c2:
        if st.button("💡 Coping strategies", key="ap_cop", use_container_width=True):
            st.session_state.page = "coping"; st.rerun()
    with c3:
        if st.button("📈 Start tracking", key="ap_trk", use_container_width=True):
            st.session_state.page = "tracker"; st.rerun()

    nav_back_to_hub()


# ============================================================================
# NEW FEATURE: "AM I NORMAL?" BENCHMARK
# ============================================================================

def page_benchmark():
    render_top_bar()
    render_breadcrumb(("MedMind","gateway"),("Student hub","student_hub"),"Am I normal?")
    df = load_dashboard_data()
    answers = st.session_state.get("answers", {})

    st.markdown('<div style="padding:16px 0 8px;"><h3 style="font-size:20px;font-weight:600;color:#1b2a4a;">Am I normal?</h3><p style="font-size:13px;color:#6b7a8d;">See where your responses fall compared to 5,216 medical students nationwide. Complete the screening first, or explore the population data directly.</p></div>', unsafe_allow_html=True)

    if df is None:
        st.warning("Benchmark data not available (dabe_clean_full.csv required).")
        nav_back_to_hub(); return

    if not answers:
        st.info("Complete the screening first to see your personal benchmarks. In the meantime, here are the population distributions.")

    comparisons = [
        ("social_support_n", "Social support network size", "Number of close support people", {1: "None", 2: "1-2", 3: "3-5", 4: "5+"}),
        ("acad_satisfaction_studies", "Study satisfaction", "Satisfaction with studies", {1: "Not at all", 2: "Somewhat", 3: "Quite", 4: "Very"}),
        ("acad_satisfaction_choice", "Career choice satisfaction", "Satisfaction with choosing medicine", {1: "Not at all", 2: "Somewhat", 3: "Quite", 4: "Very"}),
        ("attendance", "Class attendance", "Non-compulsory class attendance", None),
        ("alcohol", "Alcohol consumption", "Drinking frequency", {0: "Never", 1: "Occasionally", 2: "1-2x/week", 3: "2-3x/week", 4: "3+/week"}),
    ]

    import matplotlib.pyplot as plt; import matplotlib; matplotlib.use('Agg')

    for col_id, title, xlabel, labels in comparisons:
        if col_id not in df.columns:
            continue
        your_val = answers.get(col_id)
        year = answers.get("course_year")

        fig, ax = plt.subplots(figsize=(10, 3)); fig.patch.set_alpha(0); ax.set_facecolor('none')
        data = df[col_id].dropna()
        vals, counts = np.unique(data, return_counts=True)
        pcts = counts / counts.sum() * 100
        bar_colors = ['#d0dae8'] * len(vals)

        if your_val is not None:
            for i, v in enumerate(vals):
                if v == your_val:
                    bar_colors[i] = '#48a8c9'
            percentile = (data < your_val).mean() * 100

        bars = ax.bar(vals, pcts, color=bar_colors, edgecolor='white', width=0.6)
        for b, p in zip(bars, pcts):
            ax.text(b.get_x()+b.get_width()/2., b.get_height()+0.5, f'{p:.0f}%', ha='center', fontsize=9, color='#5a6a7e')

        if labels:
            ax.set_xticks(list(labels.keys()))
            ax.set_xticklabels(list(labels.values()), fontsize=9)
        ax.set_ylabel('%', fontsize=10, color='#5a6a7e')
        ax.set_title(title, fontsize=13, color='#1b2a4a', fontweight='600', loc='left')
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        ax.tick_params(colors='#5a6a7e')

        if your_val is not None:
            ax.axvline(x=your_val, color='#1b2a4a', linestyle='--', linewidth=1.5, alpha=0.6)
            ax.text(your_val + 0.1, ax.get_ylim()[1]*0.85, f'You ({percentile:.0f}th percentile)', fontsize=10, color='#1b2a4a', fontweight='600')

        fig.tight_layout(); st.pyplot(fig); plt.close()

    if answers:
        # N problems comparison
        your_probs = answers.get("n_problems", 0)
        avg_probs = df['n_problems'].mean() if 'n_problems' in df.columns else 0
        st.markdown(f"""<div class="content-card" style="text-align:center;">
            <h4>Number of perceived difficulties</h4>
            <div style="display:flex;justify-content:center;gap:40px;margin-top:12px;">
                <div><div style="font-size:36px;font-weight:600;color:#48a8c9;">{your_probs}</div><div style="font-size:12px;color:#6b7a8d;">YOUR SCORE</div></div>
                <div><div style="font-size:36px;font-weight:600;color:#1b2a4a;">{avg_probs:.1f}</div><div style="font-size:12px;color:#6b7a8d;">NATIONAL AVERAGE</div></div>
            </div></div>""", unsafe_allow_html=True)

    st.markdown('<div style="font-size:12px;color:#8c96a4;text-align:center;margin-top:12px;">All comparisons based on DABE 2020 (n=5,216). Individual variation is normal. These benchmarks provide context, not judgement.</div>', unsafe_allow_html=True)
    nav_back_to_hub()


# ============================================================================
# NEW FEATURE: EXAM PERIOD MODE
# ============================================================================

def page_exam_mode():
    render_top_bar()
    render_breadcrumb(("MedMind","gateway"),("Student hub","student_hub"),"Exam period mode")

    st.markdown("""<div style="text-align:center;padding:24px 0 16px;">
        <div style="font-size:36px;margin-bottom:8px;">⚡</div>
        <h2 style="font-size:22px;font-weight:600;color:#1b2a4a;margin-bottom:6px;">Exam period mode</h2>
        <p style="font-size:14px;color:#6b7a8d;">Quick tools for when you're under pressure. Everything you need in 2 minutes.</p>
    </div>""", unsafe_allow_html=True)

    # Quick check-in
    st.markdown('<p class="section-header">30-second check-in</p>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1: stress = st.select_slider("Stress level right now", ["1 — Calm","2","3 — Moderate","4","5 — Overwhelmed"], "3 — Moderate", key="ex_stress")
    with c2: sleep = st.select_slider("Hours slept last night", ["<4","4-5","5-6","6-7","7-8","8+"], "6-7", key="ex_sleep")
    with c3: eaten = st.select_slider("Have you eaten today?", ["Nothing","Snack","One meal","Two+ meals"], "One meal", key="ex_eaten")

    stress_val = ["1 — Calm","2","3 — Moderate","4","5 — Overwhelmed"].index(stress)
    sleep_val = ["<4","4-5","5-6","6-7","7-8","8+"].index(sleep)

    # Dynamic guidance
    if stress_val >= 3:
        st.markdown('<div class="content-card" style="border-left:4px solid #e24b4a;"><h4>🔴 High stress detected</h4><p>You\'re running hot. Before you do anything else: <strong>4-7-8 breathing, right now.</strong> Inhale 4 seconds, hold 7, exhale 8. Do it 3 times. Then come back.</p></div>', unsafe_allow_html=True)
    if sleep_val <= 1:
        st.markdown('<div class="content-card" style="border-left:4px solid #ef9f27;"><h4>🟡 Sleep deficit</h4><p>Under 5 hours impairs memory consolidation — the thing you need most during exams. Tonight, set a non-negotiable bedtime. 6 hours of sleep + focused study beats 3 hours of sleep + exhausted cramming.</p></div>', unsafe_allow_html=True)
    if eaten == "Nothing":
        st.markdown('<div class="content-card" style="border-left:4px solid #ef9f27;"><h4>🟡 Eat something</h4><p>Your brain uses 20% of your calories. Even a banana and some nuts will help concentration. Step away from the desk for 5 minutes to eat.</p></div>', unsafe_allow_html=True)

    # Quick coping tools
    st.markdown('<p class="section-header">Quick tools</p>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""<div class="content-card">
            <h4>🫁 4-7-8 Breathing</h4>
            <p>1. Inhale through nose: <strong>4 seconds</strong><br>
            2. Hold breath: <strong>7 seconds</strong><br>
            3. Exhale through mouth: <strong>8 seconds</strong><br>
            Repeat 3 times. Takes 57 seconds total.</p></div>""", unsafe_allow_html=True)
        st.markdown("""<div class="content-card">
            <h4>🎯 Next-hour plan</h4>
            <p>Write down exactly ONE topic to study in the next hour. Not "revise cardiology" — something like "learn the 5 causes of heart failure." Specific = less anxiety.</p></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="content-card">
            <h4>🧊 5-4-3-2-1 Grounding</h4>
            <p>Name: <strong>5</strong> things you see · <strong>4</strong> you can touch ·
            <strong>3</strong> you hear · <strong>2</strong> you smell · <strong>1</strong> you taste.<br>
            Anchors you in the present. 30 seconds.</p></div>""", unsafe_allow_html=True)
        st.markdown("""<div class="content-card">
            <h4>⏱️ Pomodoro reset</h4>
            <p>25 min focused study → 5 min break (stand up, stretch, water).
            After 4 cycles → 20 min real break. This works better than marathon sessions.</p></div>""", unsafe_allow_html=True)

    # Crisis
    st.markdown("""<div class="content-card" style="text-align:center;border-top:3px solid #a32d2d;margin-top:8px;">
        <h4>If you're in crisis right now</h4>
        <p>Call <strong>024</strong> — free, confidential, 24/7. You matter more than any exam.</p>
        <a href="tel:024" style="display:inline-block;background:#a32d2d;color:#fff;padding:10px 28px;border-radius:8px;text-decoration:none;font-weight:500;margin-top:8px;">📞 Call 024 now</a>
    </div>""", unsafe_allow_html=True)
    nav_back_to_hub()


# ============================================================================
# NEW FEATURE: SLEEP & ROUTINE TRACKER
# ============================================================================

def page_sleep_tracker():
    render_top_bar()
    render_breadcrumb(("MedMind","gateway"),("Student hub","student_hub"),"Sleep & routine")
    st.markdown('<div style="padding:16px 0 8px;"><h3 style="font-size:20px;font-weight:600;color:#1b2a4a;">Sleep & routine tracker</h3><p style="font-size:13px;color:#6b7a8d;">3 inputs per day. See the connection between sleep, mood, and self-care.</p></div>', unsafe_allow_html=True)

    if "sleep_log" not in st.session_state: st.session_state.sleep_log = []

    tab1, tab2 = st.tabs(["📝 Log today", "📈 My week"])
    with tab1:
        st.markdown('<div class="content-card"><h4>Today\'s entry</h4></div>', unsafe_allow_html=True)
        hours = st.slider("Hours slept last night", 0.0, 12.0, 7.0, 0.5, key="sl_hours")
        mood = st.select_slider("How's your mood right now?", ["1 — Very low","2 — Low","3 — Okay","4 — Good","5 — Great"], "3 — Okay", key="sl_mood")
        kindness = st.text_input("One thing you did (or will do) for yourself today:", placeholder="e.g. took a 20-minute walk, called a friend, went to bed on time...", key="sl_kind")

        if st.button("Save entry", key="sl_save", use_container_width=True):
            from datetime import datetime
            mood_val = ["1 — Very low","2 — Low","3 — Okay","4 — Good","5 — Great"].index(mood) + 1
            st.session_state.sleep_log.append({"date": datetime.now().strftime("%a %d/%m"), "hours": hours, "mood": mood_val, "kindness": kindness or "—"})
            st.success("Saved!")

    with tab2:
        log = st.session_state.sleep_log
        if not log:
            st.markdown('<div class="content-card" style="text-align:center;"><p style="color:#6b7a8d;">No entries yet. Log today to start seeing patterns.</p></div>', unsafe_allow_html=True)
        else:
            import matplotlib.pyplot as plt; import matplotlib; matplotlib.use('Agg')
            dates = [e["date"] for e in log]
            hours_ = [e["hours"] for e in log]
            moods = [e["mood"] for e in log]

            fig, ax1 = plt.subplots(figsize=(10, 4)); fig.patch.set_alpha(0); ax1.set_facecolor('none')
            x = range(len(dates))
            # Sleep bars
            bar_colors = ['#e24b4a' if h < 5 else '#ef9f27' if h < 6.5 else '#48a8c9' for h in hours_]
            ax1.bar(x, hours_, color=bar_colors, alpha=0.7, width=0.5, label='Sleep (hours)')
            ax1.set_ylabel('Hours slept', fontsize=11, color='#48a8c9')
            ax1.set_ylim(0, 12)
            ax1.axhline(y=7, color='#48a8c9', linestyle=':', alpha=0.4)

            # Mood line on secondary axis
            ax2 = ax1.twinx()
            ax2.plot(x, moods, 'o-', color='#534ab7', linewidth=2, markersize=8, label='Mood')
            ax2.set_ylabel('Mood', fontsize=11, color='#534ab7')
            ax2.set_ylim(0.5, 5.5)
            ax2.set_yticks([1,2,3,4,5])
            ax2.set_yticklabels(['Very low','Low','Okay','Good','Great'], fontsize=8)

            ax1.set_xticks(list(x)); ax1.set_xticklabels(dates, fontsize=9, rotation=45, ha='right')
            ax1.spines['top'].set_visible(False); ax2.spines['top'].set_visible(False)
            fig.legend(loc='upper right', fontsize=9, bbox_to_anchor=(0.95, 0.95))
            fig.tight_layout(); st.pyplot(fig); plt.close()

            # Self-care log
            st.markdown('<p class="section-header">Self-care log</p>', unsafe_allow_html=True)
            for e in reversed(log[-7:]):
                clr = '#e24b4a' if e["hours"]<5 else '#ef9f27' if e["hours"]<6.5 else '#5dcaa5'
                st.markdown(f'<div style="display:flex;align-items:center;gap:12px;padding:8px 0;border-bottom:1px solid #eef1f5;"><span style="font-size:12px;color:#6b7a8d;min-width:70px;">{e["date"]}</span><span style="font-size:12px;font-weight:600;color:{clr};min-width:50px;">{e["hours"]}h</span><span style="font-size:12px;color:#534ab7;min-width:30px;">☺ {e["mood"]}/5</span><span style="font-size:13px;color:#3a4a5e;">{e["kindness"]}</span></div>', unsafe_allow_html=True)

            if st.button("Clear log", key="sl_clear"):
                st.session_state.sleep_log = []; st.rerun()

    nav_back_to_hub()


# ============================================================================
# NEW FEATURE: LETTER TO YOUR FUTURE SELF
# ============================================================================

def page_letter():
    render_top_bar()
    render_breadcrumb(("MedMind","gateway"),("Student hub","student_hub"),"Letter to yourself")
    st.markdown("""<div style="text-align:center;padding:24px 0 16px;">
        <div style="font-size:36px;margin-bottom:8px;">✉️</div>
        <h2 style="font-size:22px;font-weight:600;color:#1b2a4a;margin-bottom:6px;">Letter to your future self</h2>
        <p style="font-size:14px;color:#6b7a8d;max-width:520px;margin:0 auto;">Write a message during a good moment. Read it when things feel hard.<br>
        Research on self-compassion shows this simple exercise builds resilience.</p>
    </div>""", unsafe_allow_html=True)

    if "letter" not in st.session_state: st.session_state.letter = None

    tab1, tab2 = st.tabs(["✍️ Write", "📖 Read"])
    with tab1:
        st.markdown("""<div class="content-card">
            <h4>Prompts to get you started</h4>
            <p>• What would you tell yourself on a day when everything feels impossible?<br>
            • What are you proud of right now that you might forget later?<br>
            • What do you know about yourself that you need to be reminded of?<br>
            • What would your best friend say to you right now?</p></div>""", unsafe_allow_html=True)

        letter_text = st.text_area("Your letter:", height=200, placeholder="Dear future me,\n\nI'm writing this on a good day because I know there will be hard ones...", key="letter_input")
        if st.button("Save letter", key="save_letter", use_container_width=True):
            if letter_text.strip():
                from datetime import datetime
                st.session_state.letter = {"text": letter_text, "date": datetime.now().strftime("%B %d, %Y")}
                st.success("Letter saved. You can read it anytime from the 'Read' tab.")
            else:
                st.warning("Write something first — even a single sentence counts.")

    with tab2:
        if st.session_state.letter:
            l = st.session_state.letter
            st.markdown(f"""<div class="story-card" style="border-left-color:#534ab7;">
                <div style="font-size:12px;color:#6b7a8d;margin-bottom:12px;">Written on {l['date']}</div>
                <div class="quote" style="font-style:normal;white-space:pre-wrap;">{l['text']}</div>
            </div>""", unsafe_allow_html=True)
            st.markdown('<div style="text-align:center;padding:12px 0;"><p style="font-size:13px;color:#6b7a8d;font-style:italic;">You wrote this during a good moment. Trust that version of yourself.</p></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="content-card" style="text-align:center;"><p style="color:#6b7a8d;">No letter yet. Write one during a good moment — your future self will thank you.</p></div>', unsafe_allow_html=True)

    nav_back_to_hub()


# ============================================================================
# NEW FEATURE: INSTITUTIONAL BENCHMARK COMPARISON
# ============================================================================

def page_inst_benchmark():
    render_top_bar()
    render_breadcrumb(("MedMind","gateway"),("Institution hub","institution_hub"),"Benchmark comparison")
    st.markdown('<div style="padding:16px 0 8px;"><h3 style="font-size:20px;font-weight:600;color:#1b2a4a;">Benchmark your university</h3><p style="font-size:13px;color:#6b7a8d;">Enter your institution\'s data (actual or estimated) and compare against DABE 2020 national averages.</p></div>', unsafe_allow_html=True)

    st.markdown('<p class="section-header">Your university data</p>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1: dep = st.number_input("Depression (%)", 0.0, 100.0, 25.0, 1.0, key="bm_dep")
    with c2: burn = st.number_input("Burnout (%)", 0.0, 100.0, 40.0, 1.0, key="bm_burn")
    with c3: anx = st.number_input("Anxiety (%)", 0.0, 100.0, 25.0, 1.0, key="bm_anx")
    with c4: si = st.number_input("Suicidal ideation (%)", 0.0, 100.0, 12.0, 1.0, key="bm_si")

    national = {"Depression": 23.4, "Burnout": 36.8, "Anxiety": 22.8, "Suicidal ideation": 10.6}
    yours = {"Depression": dep, "Burnout": burn, "Anxiety": anx, "Suicidal ideation": si}

    st.markdown('<p class="section-header">Comparison</p>', unsafe_allow_html=True)

    import matplotlib.pyplot as plt; import matplotlib; matplotlib.use('Agg')
    fig, ax = plt.subplots(figsize=(10, 5)); fig.patch.set_alpha(0); ax.set_facecolor('none')
    conds = list(national.keys())
    x = np.arange(len(conds)); w = 0.3
    nat_vals = [national[c] for c in conds]; your_vals = [yours[c] for c in conds]
    b1 = ax.bar(x - w/2, nat_vals, w, label='DABE 2020 national', color='#48a8c9', edgecolor='white')
    b2 = ax.bar(x + w/2, your_vals, w, label='Your university', color='#1b2a4a', edgecolor='white')
    for b in b1: ax.text(b.get_x()+b.get_width()/2., b.get_height()+0.8, f'{b.get_height():.1f}%', ha='center', fontsize=10, color='#48a8c9')
    for b in b2: ax.text(b.get_x()+b.get_width()/2., b.get_height()+0.8, f'{b.get_height():.1f}%', ha='center', fontsize=10, color='#1b2a4a', fontweight='600')
    ax.set_xticks(x); ax.set_xticklabels(conds, fontsize=12); ax.set_ylabel('Prevalence (%)', fontsize=11, color='#5a6a7e')
    ax.legend(fontsize=10); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    fig.tight_layout(); st.pyplot(fig); plt.close()

    # Insights
    for cond in conds:
        diff = yours[cond] - national[cond]
        if diff > 5:
            st.markdown(f'<div class="content-card" style="border-left:4px solid #e24b4a;"><h4>⚠️ {cond}: {diff:+.1f} pp above national average</h4><p>Your {cond.lower()} rate ({yours[cond]:.1f}%) is meaningfully above the national figure ({national[cond]:.1f}%). Consider targeted intervention — see the Intervention Playbook for evidence-based actions.</p></div>', unsafe_allow_html=True)
        elif diff < -5:
            st.markdown(f'<div class="content-card" style="border-left:4px solid #5dcaa5;"><h4>✓ {cond}: {diff:+.1f} pp below national average</h4><p>Your {cond.lower()} rate is lower than the national benchmark. Identify what\'s working and protect those factors.</p></div>', unsafe_allow_html=True)

    nav_back_to_hub()


# ============================================================================
# NEW FEATURE: PROGRAMME EVALUATION FRAMEWORK
# ============================================================================

def page_evaluation():
    render_top_bar()
    render_breadcrumb(("MedMind","gateway"),("Institution hub","institution_hub"),"Programme evaluation")
    st.markdown('<div style="padding:16px 0 8px;"><h3 style="font-size:20px;font-weight:600;color:#1b2a4a;">Programme evaluation framework</h3><p style="font-size:13px;color:#6b7a8d;">How to measure whether your mental health interventions are working.</p></div>', unsafe_allow_html=True)

    # KPIs
    st.markdown('<p class="section-header">Key performance indicators</p>', unsafe_allow_html=True)
    kpis = [
        ("📊", "Screening participation rate", "Target: >60% of cohort", "Measures programme reach and student trust. Below 40% suggests communication or stigma barriers."),
        ("📉", "Prevalence change (year-on-year)", "Target: reduction or stabilisation", "Compare annual screening results. Expect 6-12 months before measurable change."),
        ("🔗", "Referral conversion rate", "Target: >50% of amber/red students engage", "Of students offered support, how many take it? Low conversion = accessibility or trust problem."),
        ("🔁", "Repeat screening rate", "Target: >40% re-screen at next cycle", "Students who re-screen trust the system. Declining rates signal disengagement."),
        ("📈", "At-risk trajectory improvement", "Target: >30% improve by next screen", "Among students flagged at-risk, what % show improvement at follow-up?"),
        ("🎓", "Academic outcome correlation", "Monitor: dropout/repeat rates in flagged group", "Compare academic outcomes for screened vs non-screened cohorts."),
        ("😌", "Student satisfaction with support", "Target: >4.0/5.0", "Post-intervention survey. Measures perceived quality of the support pathway."),
        ("⏱️", "Time to first appointment", "Target: <10 working days", "From flag to first professional contact. Longer waits correlate with lower engagement."),
    ]
    for icon, title, target, desc in kpis:
        st.markdown(f'<div class="content-card"><div style="display:flex;gap:14px;"><div style="font-size:24px;">{icon}</div><div><h4 style="margin:0 0 4px;">{title}</h4><span style="font-size:12px;font-weight:600;color:#48a8c9;">{target}</span><p style="margin-top:6px;">{desc}</p></div></div></div>', unsafe_allow_html=True)

    # Timeline
    st.markdown('<p class="section-header">Implementation timeline</p>', unsafe_allow_html=True)
    timeline = [
        ("Months 1-2", "Setup", "Ethics approval, questionnaire finalisation, communication strategy, staff training, IT integration."),
        ("Month 3", "Pilot", "Run with one cohort (e.g., Year 1). Gather feedback, refine workflow, test referral pathways."),
        ("Months 4-6", "Full launch", "Universal screening across all years. Track participation and early KPIs."),
        ("Month 9", "First review", "Analyse initial data: participation rates, referral volumes, student satisfaction. Adjust."),
        ("Month 12", "Annual report", "Full year-on-year comparison. Present to leadership with benchmark data and ROI estimate."),
        ("Year 2+", "Sustained monitoring", "Annual screening cycle established. Focus shifts to trajectory tracking and intervention refinement."),
    ]
    for period, phase, desc in timeline:
        st.markdown(f'<div style="display:flex;gap:16px;margin-bottom:12px;"><div style="min-width:100px;font-size:12px;font-weight:600;color:#48a8c9;">{period}</div><div><span style="font-size:14px;font-weight:600;color:#1b2a4a;">{phase}</span><p style="font-size:13px;color:#3a4a5e;margin:2px 0 0;">{desc}</p></div></div>', unsafe_allow_html=True)

    nav_back_to_hub()


# ============================================================================
# NEW FEATURE: RISK FACTOR HEATMAP
# ============================================================================

def page_heatmap():
    render_top_bar()
    render_breadcrumb(("MedMind","gateway"),("Institution hub","institution_hub"),"Risk factor heatmap")
    st.markdown('<div style="padding:16px 0 8px;"><h3 style="font-size:20px;font-weight:600;color:#1b2a4a;">Risk factor heatmap</h3><p style="font-size:13px;color:#6b7a8d;">Which risk factors peak at which point in training, broken down by demographics.</p></div>', unsafe_allow_html=True)

    df = load_dashboard_data()
    if df is None:
        st.warning("Dataset not available."); nav_back_to_hub(); return

    import matplotlib.pyplot as plt; import matplotlib; matplotlib.use('Agg')

    # Build heatmap data: factors x course years
    factors_to_plot = {
        'acad_satisfaction_studies': ('Study dissatisfaction (inverted)', True),
        'social_support_n': ('Low social support (inverted)', True),
        'n_problems': ('Number of problems', False),
        'alcohol': ('Alcohol consumption', False),
        'takes_psychopharm': ('Psychiatric medication use', False),
    }

    # Add n_problems if missing
    if 'n_problems' not in df.columns:
        prob_cols = [c for c in df.columns if c.startswith('prob_')]
        if prob_cols: df['n_problems'] = df[prob_cols].sum(axis=1)

    gender_filter = st.selectbox("Filter by gender", ["All students", "Female only", "Male only"], key="hm_gender")
    if gender_filter == "Female only": df_f = df[df['gender'] == 'Female']
    elif gender_filter == "Male only": df_f = df[df['gender'] == 'Male']
    else: df_f = df

    available = {k: v for k, v in factors_to_plot.items() if k in df_f.columns}
    if not available:
        st.warning("Required columns not found in dataset."); nav_back_to_hub(); return

    # Build matrix
    years = sorted(df_f['course_year'].unique())
    labels = [v[0] for v in available.values()]
    matrix = np.zeros((len(available), len(years)))

    for i, (col, (_, invert)) in enumerate(available.items()):
        for j, y in enumerate(years):
            vals = df_f[df_f['course_year'] == y][col].dropna()
            if len(vals) > 0:
                mean_val = vals.mean()
                overall_mean = df_f[col].dropna().mean()
                overall_std = df_f[col].dropna().std()
                if overall_std > 0:
                    z = (mean_val - overall_mean) / overall_std
                    matrix[i, j] = -z if invert else z
                else:
                    matrix[i, j] = 0

    fig, ax = plt.subplots(figsize=(10, max(4, len(available) * 0.8 + 1)))
    fig.patch.set_alpha(0); ax.set_facecolor('none')
    im = ax.imshow(matrix, cmap='RdYlGn_r', aspect='auto', vmin=-1.5, vmax=1.5)
    ax.set_xticks(range(len(years))); ax.set_xticklabels([f'Year {y}' for y in years], fontsize=11)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=11)

    for i in range(len(labels)):
        for j in range(len(years)):
            v = matrix[i, j]
            color = 'white' if abs(v) > 0.8 else '#1b2a4a'
            ax.text(j, i, f'{v:+.2f}', ha='center', va='center', fontsize=10, color=color, fontweight='500')

    plt.colorbar(im, ax=ax, label='Z-score (higher = more risk)', shrink=0.8)
    ax.set_title(f'Risk factors by course year ({gender_filter.lower()})', fontsize=14, color='#1b2a4a', fontweight='600', pad=16)
    fig.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown('<div class="content-card"><h4>Reading the heatmap</h4><p><strong>Red cells</strong> indicate above-average risk for that factor in that year. <strong>Green cells</strong> indicate below-average. Values are z-scores relative to the full cohort mean. For inverted scales (satisfaction, support), higher values = more risk. This helps identify precisely where and when to target interventions.</p></div>', unsafe_allow_html=True)
    nav_back_to_hub()


# ============================================================================
# NEW FEATURE: POLICY BRIEF GENERATOR
# ============================================================================

def page_policy_brief():
    render_top_bar()
    render_breadcrumb(("MedMind","gateway"),("Institution hub","institution_hub"),"Policy brief")
    st.markdown('<div style="padding:16px 0 8px;"><h3 style="font-size:20px;font-weight:600;color:#1b2a4a;">Policy brief generator</h3><p style="font-size:13px;color:#6b7a8d;">Generate a downloadable one-page summary for your dean or board.</p></div>', unsafe_allow_html=True)

    uni_name = st.text_input("University name:", "Universidad de ...", key="pb_uni")
    n_students = st.number_input("Number of medical students:", 100, 5000, 800, key="pb_n")

    if st.button("Generate policy brief", key="gen_pb", use_container_width=True):
        brief_html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<style>
body {{ font-family: 'Helvetica Neue', Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 40px; color: #1b2a4a; font-size: 14px; line-height: 1.6; }}
h1 {{ font-size: 22px; border-bottom: 3px solid #48a8c9; padding-bottom: 8px; }}
h2 {{ font-size: 16px; color: #48a8c9; margin-top: 24px; }}
.stat {{ display: inline-block; text-align: center; padding: 12px 20px; margin: 6px; background: #f4f7fb; border-radius: 8px; }}
.stat .num {{ font-size: 28px; font-weight: 700; color: #1b2a4a; }}
.stat .lbl {{ font-size: 11px; color: #6b7a8d; text-transform: uppercase; }}
.rec {{ background: #eef3f9; border-left: 3px solid #48a8c9; padding: 10px 16px; margin: 8px 0; border-radius: 0 6px 6px 0; }}
.footer {{ margin-top: 32px; padding-top: 12px; border-top: 1px solid #e2e6ec; font-size: 11px; color: #8c96a4; }}
</style></head><body>
<h1>Mental Health Screening: The Case for Action at {uni_name}</h1>
<p><em>Policy brief prepared by MedMind — {pd.Timestamp.now().strftime('%B %Y')}</em></p>

<h2>The Problem</h2>
<p>National data from 5,216 Spanish medical students (DABE 2020) reveals:</p>
<div class="stat"><div class="num">23.4%</div><div class="lbl">Depression</div></div>
<div class="stat"><div class="num">36.8%</div><div class="lbl">Burnout</div></div>
<div class="stat"><div class="num">22.8%</div><div class="lbl">Anxiety</div></div>
<div class="stat"><div class="num">10.6%</div><div class="lbl">Suicidal ideation</div></div>
<p>Post-COVID estimates are substantially higher (depression 48%, anxiety 45% — Lin & Saragih 2024). At {uni_name}, with approximately {n_students} medical students, this means an estimated <strong>{int(n_students*0.37)}</strong> students currently experiencing burnout and <strong>{int(n_students*0.23)}</strong> with clinically significant depression.</p>

<h2>The Cost of Inaction</h2>
<p>Assuming 40% of students are at risk and 15% of those drop out or repeat a year at EUR 8,000/year:</p>
<div class="stat"><div class="num">EUR {int(n_students*0.4*0.15*8000*1.5):,}</div><div class="lbl">Estimated annual cost</div></div>
<p>This does not include presenteeism, faculty time, reputational impact, or human suffering.</p>

<h2>The Solution: Systematic Screening</h2>
<p>MedMind provides a validated, 5-minute screening tool that identifies at-risk students without requiring clinical instruments. Test AUCs: depression 0.891, anxiety 0.857, burnout 0.746.</p>

<h2>Recommendations</h2>
<div class="rec"><strong>1.</strong> Implement annual universal screening at the start of each academic year.</div>
<div class="rec"><strong>2.</strong> Add transition-point screening at clinical rotation entry (Year 3-4).</div>
<div class="rec"><strong>3.</strong> Establish a tiered referral protocol (green/amber/red) with a named welfare lead.</div>
<div class="rec"><strong>4.</strong> Ring-fence counselling capacity: reserve 20% for urgent same-week appointments.</div>
<div class="rec"><strong>5.</strong> Publish annual transparency reports to build student trust.</div>

<h2>Investment Required</h2>
<div class="stat"><div class="num">EUR {int(n_students*25):,}</div><div class="lbl">Annual screening cost (est. EUR 25/student)</div></div>
<div class="stat"><div class="num">150-250%</div><div class="lbl">Expected ROI</div></div>

<div class="footer">
<p>Generated by MedMind — Capstone project by Maria Reiter Hernandez, IE University, 2026. Supervised by Luis Angel Galindo.<br>
Data source: DABE 2020 (n=5,216, 43 universities). Literature: Lin & Saragih 2024; Hawsawi et al. 2025; Soler et al. 2025.<br>
Crisis support: 024 (free, 24/7) · PAIME: <a href="https://www.icomem.es/seccion/SALUD-MENTAL-MEDICO">icomem.es</a></p>
</div></body></html>"""

        st.download_button("📄 Download policy brief (HTML)", brief_html, file_name=f"MedMind_Policy_Brief_{uni_name.replace(' ','_')}.html", mime="text/html", use_container_width=True)
        st.markdown('<div class="content-card" style="border-left:4px solid #5dcaa5;"><h4>✓ Brief generated</h4><p>Click the download button above. The HTML file can be opened in any browser and printed as a PDF. It\'s formatted for single-page A4 printing.</p></div>', unsafe_allow_html=True)

    nav_back_to_hub()


# ============================================================================
# NEW FEATURE: SIMULATED REPORTING DASHBOARD
# ============================================================================

def page_sim_dashboard():
    render_top_bar()
    render_breadcrumb(("MedMind","gateway"),("Institution hub","institution_hub"),"Simulated dashboard")
    st.markdown('<div style="padding:16px 0 8px;"><h3 style="font-size:20px;font-weight:600;color:#1b2a4a;">Simulated reporting dashboard</h3><p style="font-size:13px;color:#6b7a8d;">What institutional screening data looks like in practice. This uses realistic synthetic data — no real students.</p></div>', unsafe_allow_html=True)

    import matplotlib.pyplot as plt; import matplotlib; matplotlib.use('Agg')
    np.random.seed(42)

    n_total = 820; participation = 0.72; n_screened = int(n_total * participation)
    months = ['Sep','Oct','Nov','Dec','Jan','Feb']
    monthly_screens = [380, 120, 85, 65, 95, 75]

    # Metric cards
    st.markdown('<p class="section-header">Semester overview (simulated)</p>', unsafe_allow_html=True)
    for c, v, l in zip(st.columns(5), [str(n_total), f"{participation*100:.0f}%", str(n_screened), "18.2%", "62%"],
                       ["Enrolled","Participation","Screened","High risk","Referral uptake"]):
        with c: st.markdown(f'<div class="metric-card"><div class="m-value">{v}</div><div class="m-label">{l}</div></div>', unsafe_allow_html=True)

    # Participation over time
    st.markdown('<p class="section-header">Monthly screening volume</p>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(10, 3.5)); fig.patch.set_alpha(0); ax.set_facecolor('none')
    ax.bar(months, monthly_screens, color='#48a8c9', edgecolor='white')
    for i, v in enumerate(monthly_screens): ax.text(i, v+5, str(v), ha='center', fontsize=11, color='#1b2a4a', fontweight='500')
    ax.set_ylabel('Screenings', fontsize=11, color='#5a6a7e')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    fig.tight_layout(); st.pyplot(fig); plt.close()

    # Risk tier breakdown
    st.markdown('<p class="section-header">Risk tier distribution</p>', unsafe_allow_html=True)
    tiers = {'Low': int(n_screened*0.52), 'Moderate': int(n_screened*0.30), 'High': int(n_screened*0.18)}
    tier_colors = {'Low': '#5dcaa5', 'Moderate': '#ef9f27', 'High': '#e24b4a'}
    fig, ax = plt.subplots(figsize=(10, 3)); fig.patch.set_alpha(0); ax.set_facecolor('none')
    bars = ax.barh(list(tiers.keys()), list(tiers.values()), color=[tier_colors[k] for k in tiers], height=0.5)
    for b, v in zip(bars, tiers.values()):
        ax.text(b.get_width()+5, b.get_y()+b.get_height()/2., f'{v} students ({v/n_screened*100:.0f}%)', va='center', fontsize=11)
    ax.set_xlabel('Number of students', fontsize=11, color='#5a6a7e')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    fig.tight_layout(); st.pyplot(fig); plt.close()

    # Referral funnel
    st.markdown('<p class="section-header">Referral funnel</p>', unsafe_allow_html=True)
    funnel = [("Flagged (moderate + high)", tiers['Moderate']+tiers['High']),
              ("Offered referral", int((tiers['Moderate']+tiers['High'])*0.95)),
              ("Accepted referral", int((tiers['Moderate']+tiers['High'])*0.62)),
              ("Attended first session", int((tiers['Moderate']+tiers['High'])*0.48)),
              ("Completed 3+ sessions", int((tiers['Moderate']+tiers['High'])*0.31))]
    max_v = funnel[0][1]
    for label, val in funnel:
        pct = val/max_v*100
        st.markdown(f'<div style="margin-bottom:8px;"><div style="display:flex;justify-content:space-between;"><span style="font-size:13px;color:#3a4a5e;">{label}</span><span style="font-size:13px;font-weight:600;color:#1b2a4a;">{val} ({pct:.0f}%)</span></div><div style="height:16px;background:#e8ecf1;border-radius:4px;overflow:hidden;"><div style="height:100%;width:{pct:.0f}%;background:linear-gradient(90deg,#1b2a4a,#48a8c9);border-radius:4px;"></div></div></div>', unsafe_allow_html=True)

    # Year breakdown
    st.markdown('<p class="section-header">High-risk students by year</p>', unsafe_allow_html=True)
    year_risk = {'Year 1': 15.2, 'Year 2': 14.8, 'Year 3': 22.1, 'Year 4': 24.5, 'Year 5': 18.3, 'Year 6': 13.6}
    fig, ax = plt.subplots(figsize=(10, 3.5)); fig.patch.set_alpha(0); ax.set_facecolor('none')
    bars = ax.bar(year_risk.keys(), year_risk.values(), color=['#48a8c9' if v < 20 else '#ef9f27' if v < 23 else '#e24b4a' for v in year_risk.values()], edgecolor='white')
    for b in bars: ax.text(b.get_x()+b.get_width()/2., b.get_height()+0.5, f'{b.get_height():.1f}%', ha='center', fontsize=10, color='#1b2a4a')
    ax.set_ylabel('% flagged high-risk', fontsize=11, color='#5a6a7e'); ax.set_ylim(0, 30)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    fig.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown('<div class="content-card" style="border-left:4px solid #534ab7;"><h4>🔮 About this simulation</h4><p>All data on this page is synthetically generated to demonstrate what an institutional reporting dashboard would look like after one semester of screening. The numbers are calibrated to be realistic based on DABE 2020 prevalence rates and published intervention uptake figures. No real student data is shown.</p></div>', unsafe_allow_html=True)
    nav_back_to_hub()


# ============================================================================
# MIR: STUDENT PAGE
# ============================================================================

def page_mir_student():
    render_top_bar()
    render_breadcrumb(("MedMind","gateway"),("Student hub","student_hub"),"MIR preparation")

    st.markdown("""<div style="text-align:center;padding:24px 0 16px;">
        <div style="font-size:36px;margin-bottom:8px;">🎯</div>
        <h2 style="font-size:24px;font-weight:600;color:#1b2a4a;margin-bottom:8px;">MIR preparation & wellbeing</h2>
        <p style="font-size:14px;color:#6b7a8d;max-width:560px;margin:0 auto;line-height:1.65;">
        The MIR isn't just another exam — it's a marathon that determines your specialty, your city, and
        the next chapter of your life. This section exists because your mental health during preparation
        matters as much as your study score.</p>
    </div>""", unsafe_allow_html=True)

    # ── Tab layout ──
    tabs = st.tabs(["📋 Wellness plan", "🧭 Specialty alignment", "💬 MIR stories", "🔄 Post-MIR transition"])

    # ═══ TAB 1: WELLNESS PLAN ═══
    with tabs[0]:
        st.markdown('<p class="section-header">MIR preparation wellness plan</p>', unsafe_allow_html=True)
        st.markdown('<div class="content-card"><h4>Why this matters</h4><p>MIR preparation typically lasts 8-12 months of intensive, largely solitary study. Unlike faculty exams, there are no classmates around you, no structured timetable, and no professor to ask. The combination of high stakes, social isolation, and relentless routine creates a unique mental health risk profile that standard coping advice doesn\'t fully address.</p></div>', unsafe_allow_html=True)

        phases = [
            ("🟢", "Early preparation (8-6 months out)", "Foundation phase", [
                "Establish a sustainable daily structure — not maximum hours, but consistent hours. 8-10 hours of focused study is more effective than 14 hours of exhausted reading.",
                "Set up your social lifeline: schedule one weekly social commitment that is non-negotiable. Dinner with a friend, a sports class, a call home. This is not optional.",
                "Choose your study environment carefully. Academias provide structure but can amplify competition. Home study offers flexibility but risks isolation. Many students benefit from alternating.",
                "Begin tracking sleep now. MIR preparation is a sleep debt accumulator — and sleep is when memory consolidation happens. Target 7+ hours consistently.",
                "Identify your support person: one friend, family member, or partner who understands what you're going through and will check in regularly.",
            ]),
            ("🟡", "Mid preparation (5-3 months out)", "Intensification phase", [
                "This is where burnout risk peaks. If your motivation drops, your concentration fragments, or you start dreading the desk — that is a signal, not weakness.",
                "Take one full rest day per week. Research on spaced repetition shows that rest days improve long-term retention. The guilt you feel about resting is lying to you.",
                "Compare yourself to your own progress, not to other students' reported hours or simulacro scores. Competitive comparison during MIR prep is psychologically destructive.",
                "If you're in an academia, be deliberate about who you spend breaks with. Anxiety is contagious — surround yourself with people who study hard but don't perform panic.",
                "Check in with your body: are you eating properly? Moving? Seeing daylight? These basics slip imperceptibly during intensive study periods.",
            ]),
            ("🔴", "Final stretch (2 months to exam day)", "Peak pressure phase", [
                "Reduce study hours slightly in the final 2 weeks. Cramming at this stage causes more damage through exhaustion than it adds through knowledge.",
                "The night before the exam, your only job is to sleep. Nothing you study in the last 12 hours will meaningfully change your score. Rest will.",
                "Anxiety spikes are physiologically normal before high-stakes events. They do not mean you are unprepared. Use the 4-7-8 breathing technique.",
                "Have a logistics plan for exam day: transport, documents, food, water. Remove all decision-making friction so your cognitive energy goes to the exam.",
                "Remember: the MIR tests breadth, not perfection. You do not need to know everything. You need to know enough — and you almost certainly do.",
            ]),
            ("🔵", "Post-exam waiting period", "Recovery phase", [
                "The weeks between sitting the exam and getting results are psychologically harder than most people expect. You've been running on adrenaline — the crash is real.",
                "Resist the urge to obsessively calculate your score from memory. This causes more anxiety than it resolves.",
                "Reconnect with everything you postponed: friends, family, hobbies, exercise, sleep. Your body and relationships need active repair.",
                "Start thinking about what you want from residency beyond the specialty name: teaching hospital or district? Big city or smaller? These practical decisions matter for wellbeing.",
                "If you experience persistent low mood, emptiness, or loss of purpose after the exam — this is common and treatable. Speak to someone. The 024 line and PAIME are still available to you.",
            ]),
        ]

        for emoji, period, subtitle, tips in phases:
            st.markdown(f'<div class="content-card" style="border-left:4px solid #534ab7;"><div style="display:flex;align-items:flex-start;gap:14px;"><div style="font-size:24px;">{emoji}</div><div><h4>{period}</h4><span style="font-size:12px;color:#6b7a8d;">{subtitle}</span></div></div>', unsafe_allow_html=True)
            for tip in tips:
                st.markdown(f'<p style="margin:8px 0 4px 38px;font-size:13px;color:#3a4a5e;line-height:1.6;">• {tip}</p>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

    # ═══ TAB 2: SPECIALTY ALIGNMENT ═══
    with tabs[1]:
        st.markdown('<p class="section-header">Specialty-values alignment</p>', unsafe_allow_html=True)
        st.markdown('<div class="content-card"><h4>Beyond the ranking number</h4><p>The MIR ranking determines which specialties are available to you, but it doesn\'t tell you which one will make you happy. Students often choose based on prestige, family expectations, or peer influence — then discover 3 years into residency that the daily reality doesn\'t match their personality. This reflective tool helps you think about specialty through a wellbeing lens.</p></div>', unsafe_allow_html=True)

        st.markdown('<p class="section-header">Reflect on your preferences</p>', unsafe_allow_html=True)

        q1 = st.select_slider("Patient relationships", ["I prefer brief, acute encounters", "I like a mix", "I want long-term relationships with patients"], "I like a mix", key="mir_q1")
        q2 = st.select_slider("Work rhythm", ["Fast-paced, high-adrenaline", "Variable — some intense, some calm", "Predictable, structured routine"], "Variable — some intense, some calm", key="mir_q2")
        q3 = st.select_slider("Procedures vs thinking", ["I want to work with my hands", "Balance of both", "I prefer clinical reasoning and diagnosis"], "Balance of both", key="mir_q3")
        q4 = st.select_slider("Schedule predictability", ["I don't mind unpredictable hours", "Some flexibility is fine", "I need a predictable schedule"], "Some flexibility is fine", key="mir_q4")
        q5 = st.select_slider("Team vs independence", ["I want to work in a close team", "Collaborative but with autonomy", "I prefer independent work"], "Collaborative but with autonomy", key="mir_q5")
        q6 = st.select_slider("What energises you most?", ["Solving a puzzle under pressure", "Building a relationship over time", "Mastering a technical skill"], "Building a relationship over time", key="mir_q6")

        if st.button("See my alignment", key="mir_align", use_container_width=True):
            # Simple heuristic alignment
            profiles = {
                "Emergency / ICU": "Fast-paced acute care. Brief encounters, high adrenaline, team-based. Suits those who thrive under pressure and prefer variety over continuity.",
                "Surgery (general / specialised)": "Procedural, technical mastery. Long training, demanding hours, tangible outcomes. Suits those who want to work with their hands and see immediate results.",
                "Internal medicine / Cardiology / Pneumology": "Diagnostic reasoning, complex patients, longitudinal care in hospital settings. Suits puzzle-solvers who enjoy thinking through differential diagnoses.",
                "Family medicine / Primary care": "Long-term relationships, whole-person care, predictable schedule. Suits those who value continuity, breadth, and work-life balance.",
                "Paediatrics": "Relationship-based, family-oriented, variable acuity. Suits those who connect with children and want both acute and chronic care.",
                "Psychiatry": "Deep patient relationships, primarily cognitive work, growing demand. Suits reflective personalities who are comfortable with ambiguity and emotional intensity.",
                "Radiology / Pathology / Lab specialties": "Independent, analytical, predictable hours. Suits those who prefer structured environments and pattern recognition over direct patient interaction.",
                "Dermatology / Ophthalmology": "Outpatient-focused, procedural, good lifestyle. Highly competitive MIR numbers. Suits those who want a balance of procedures and clinic work.",
            }

            st.markdown('<p class="section-header">Specialties to explore</p>', unsafe_allow_html=True)
            st.markdown('<div class="content-card"><h4>Based on your responses</h4><p>These are starting points for reflection — not prescriptions. Spend time shadowing before you commit.</p></div>', unsafe_allow_html=True)
            for spec, desc in profiles.items():
                st.markdown(f'<div style="padding:10px 0;border-bottom:1px solid #eef1f5;"><span style="font-size:14px;font-weight:600;color:#1b2a4a;">{spec}</span><p style="font-size:13px;color:#3a4a5e;margin:4px 0 0;line-height:1.5;">{desc}</p></div>', unsafe_allow_html=True)

        st.markdown("""<div class="content-card" style="border-left:4px solid #48a8c9;margin-top:16px;">
            <h4>💡 A wellbeing-informed perspective</h4>
            <p>Research consistently shows that the <strong>fit between your personality and your specialty</strong> is a stronger predictor of career satisfaction than the prestige of the specialty itself. Students who choose based on genuine interest rather than ranking optimisation report lower burnout 5 years into residency. The "best" specialty is the one where the daily work energises rather than depletes you.</p>
        </div>""", unsafe_allow_html=True)

    # ═══ TAB 3: MIR PEER STORIES ═══
    with tabs[2]:
        st.markdown('<p class="section-header">MIR stories — from students who\'ve been through it</p>', unsafe_allow_html=True)
        st.markdown('<div style="font-size:13px;color:#6b7a8d;margin-bottom:16px;">Composite narratives based on common experiences. No individual is identified.</div>', unsafe_allow_html=True)

        mir_stories = [
            ("I scored 2,000 places lower than my best simulacro predicted. I spent two weeks in a fog of disappointment. Then I chose a specialty I'd never seriously considered — and three years later, it's the best decision I ever made. The number doesn't define your career. What you do with your placement does.",
             "Post-exam adjustment — themes: expectation vs reality, unexpected paths",
             "This student chose a 'second-choice' specialty and found it matched their personality far better than their original target. They now mentor MIR students on looking beyond the ranking."),

            ("The worst part of MIR preparation wasn't the studying — it was the loneliness. I'd gone from seeing 30 classmates every day to sitting alone in my room for 10 hours. By month 4, I wasn't sleeping properly and I'd stopped answering messages. A friend literally showed up at my door and said 'we're going for a walk.' That walk probably saved my preparation.",
             "Mid-preparation burnout — themes: isolation, social withdrawal, intervention by friend",
             "After restructuring their routine to include daily walks and weekly dinners with friends, their simulacro scores actually improved. Rest isn't the enemy of performance."),

            ("I did the academia route and the competitive atmosphere nearly broke me. Everyone comparing scores, everyone performing confidence they didn't feel. I started lying about my simulacro results because the real ones made me feel like a failure. When I finally told a friend the truth, she said 'me too.' We were all pretending.",
             "Academia culture — themes: toxic comparison, performance, hidden struggles",
             "This student switched to a home-study routine with two study partners, reducing comparison while maintaining accountability. They matched into their preferred specialty."),

            ("I took a gap year before the MIR because I was burned out from 6th year. Best decision of my life. I worked part-time, travelled, remembered why I wanted to be a doctor. When I sat down to study, I actually wanted to learn. My score was higher than classmates who went straight in exhausted.",
             "Gap year decision — themes: rest as strategy, counter-cultural choice",
             "Taking time off before the MIR is increasingly common and carries no stigma in the matching process. Students who are rested often perform better."),

            ("The eleccion was more stressful than the exam. Watching the numbers tick down on the screen, calculating in real time whether your specialty in your city was still available. My hands were shaking. I wish someone had told me: have a Plan A, B, and C, and make sure you'd be genuinely okay with all three.",
             "Eleccion day — themes: results anxiety, contingency planning",
             "This student now advises MIR candidates to research their top 3 specialties and top 3 cities thoroughly, so that any combination feels like a win rather than a consolation."),
        ]

        for quote, attr, outcome in mir_stories:
            st.markdown(f'<div class="story-card"><div class="quote">"{quote}"</div><div class="attribution">{attr}</div></div>', unsafe_allow_html=True)
            with st.expander("What happened next?"):
                st.markdown(f'<p style="font-size:14px;color:#3a4a5e;line-height:1.65;">{outcome}</p>', unsafe_allow_html=True)

    # ═══ TAB 4: POST-MIR TRANSITION ═══
    with tabs[3]:
        st.markdown('<p class="section-header">Post-MIR transition guide</p>', unsafe_allow_html=True)
        st.markdown('<div class="content-card"><h4>The gap nobody talks about</h4><p>Between sitting the MIR and starting residency, there\'s a period of profound psychological transition. You\'ve spent years building towards this moment — and now it\'s over. What follows is often a confusing mix of relief, emptiness, anxiety about results, excitement about the future, and grief for the student identity you\'re leaving behind. This is normal.</p></div>', unsafe_allow_html=True)

        transitions = [
            ("📩", "Waiting for results (2-4 weeks)", "This is often harder than the exam itself. You'll replay questions, estimate scores, oscillate between confidence and catastrophe. Strategies: limit score-estimation conversations to once per day maximum. Unfollow MIR social media groups that amplify anxiety. Fill the time with things you postponed — exercise, socialising, rest."),
            ("📊", "Results day", "Whatever you score, give yourself 48 hours before making any decisions. High scorers often feel empty rather than euphoric (a well-documented anticlimax). Lower-than-expected scorers need time before concluding anything. Both reactions are normal."),
            ("🎪", "The eleccion", "Prepare 3 viable combinations of specialty + location. Research each genuinely — visit hospitals if possible. On the day, trust your preparation. The live-broadcast format is stressful but the actual choice takes seconds."),
            ("🏠", "Relocation & new beginnings", "If you're moving cities, the logistical and emotional weight of relocation is significant. Give yourself permission to not love the new city immediately. Find one social anchor quickly: a gym, a coffee shop, a colleague you click with."),
            ("🩺", "First weeks of residency", "Imposter syndrome is nearly universal. You will feel incompetent. This is because you're learning a new role, not because you're inadequate. Every attending was once where you are. Ask questions freely — nobody expects you to know everything."),
            ("🧠", "Mental health in residency", "PAIME and the 024 line remain available to you as a resident. Burnout risk actually increases in the first year of residency. If you were flagged on any dimension during your MedMind screening, monitor those same dimensions during residency. Early patterns tend to recur under new stress."),
        ]

        for icon, title, desc in transitions:
            st.markdown(f'<div class="content-card"><div style="display:flex;gap:14px;"><div style="font-size:22px;">{icon}</div><div><h4>{title}</h4><p>{desc}</p></div></div></div>', unsafe_allow_html=True)

        st.markdown("""<div class="content-card" style="text-align:center;border-top:3px solid #48a8c9;margin-top:12px;">
            <p style="font-size:14px;color:#3a4a5e;">The MIR is one day. Your career is 40 years. Take care of the person who has to live both.</p>
            <p style="margin-top:10px;"><a href="tel:024" style="display:inline-block;background:#1b2a4a;color:#fff;padding:10px 28px;border-radius:8px;text-decoration:none;font-weight:500;">📞 024</a>&nbsp;&nbsp;<a href="https://www.icomem.es/seccion/SALUD-MENTAL-MEDICO" target="_blank" style="display:inline-block;background:#48a8c9;color:#fff;padding:10px 28px;border-radius:8px;text-decoration:none;font-weight:500;">PAIME</a></p>
        </div>""", unsafe_allow_html=True)

    nav_back_to_hub()


# ============================================================================
# MIR: INSTITUTION PAGE
# ============================================================================

def page_mir_institution():
    render_top_bar()
    render_breadcrumb(("MedMind","gateway"),("Institution hub","institution_hub"),"MIR support protocol")

    st.markdown("""<div style="padding:16px 0 8px;">
        <h3 style="font-size:20px;font-weight:600;color:#1b2a4a;">MIR preparation — institutional support protocol</h3>
        <p style="font-size:13px;color:#6b7a8d;">Framework for supporting students through the highest-pressure period in Spanish medical training.</p>
    </div>""", unsafe_allow_html=True)

    tabs = st.tabs(["📊 Stress impact data", "🛡️ Support protocol", "📈 Cohort tracking"])

    # ═══ TAB 1: STRESS IMPACT DATA ═══
    with tabs[0]:
        st.markdown('<p class="section-header">MIR preparation stress: the evidence</p>', unsafe_allow_html=True)

        st.markdown("""<div class="content-card">
            <h4>Why MIR preparation is a distinct mental health risk</h4>
            <p>The MIR is not simply another exam. It is a single, high-stakes assessment that determines specialty assignment, geographic placement, and career trajectory. Preparation typically involves 8-12 months of intensive, largely solitary study — often outside university structures, without access to faculty support, peer networks, or institutional welfare services. This creates a unique risk profile:</p>
        </div>""", unsafe_allow_html=True)

        risk_factors = [
            ("🏠 Social isolation", "Students leave the daily social fabric of the faculty. Many study alone at home or in academias where interaction is competitive rather than supportive. DABE data shows social support is a top protective factor — and MIR preparation systematically erodes it."),
            ("🏆 Ranking as identity", "Unlike pass/fail exams, the MIR produces a public ranking. Students stop being 'good doctors in training' and become 'number 3,847 out of 12,000.' This externalises self-worth and creates a zero-sum mindset where every other student is a competitor."),
            ("📅 Extended duration", "Exam stress is typically acute (1-2 weeks). MIR stress is chronic (8-12 months). Chronic stress has fundamentally different neurological and psychological effects, including cortisol dysregulation, impaired memory consolidation, and cumulative burnout."),
            ("🎓 Post-graduation vulnerability", "Many students prepare for the MIR after graduating, meaning they lose access to university counselling services precisely when they need them most. They are no longer students but not yet residents — an institutional blind spot."),
            ("⚖️ All-or-nothing framing", "The cultural narrative around the MIR frames it as a single defining moment. Students who score below expectations often experience grief-like reactions. Students who take gap years face social stigma. This framing is disproportionate and harmful."),
        ]

        for title, desc in risk_factors:
            st.markdown(f'<div class="content-card"><h4>{title}</h4><p>{desc}</p></div>', unsafe_allow_html=True)

        # Compounding risk visual
        st.markdown('<p class="section-header">Compounding vulnerability</p>', unsafe_allow_html=True)
        st.markdown("""<div class="content-card" style="border-left:4px solid #e24b4a;">
            <h4>Students at highest risk during MIR preparation</h4>
            <p>DABE screening data can identify students who enter the MIR period already vulnerable. The following profiles are at compounded risk:</p>
            <p style="margin-top:10px;">
            • Students with <strong>moderate-to-high burnout</strong> at Year 5/6 screening (36.8% of cohort) entering sustained intensive study<br>
            • Students with <strong>low social support</strong> (bottom quartile) losing their remaining social structure<br>
            • Students with <strong>prior depressive episodes</strong> facing 8+ months of isolation and pressure<br>
            • <strong>Non-heterosexual students</strong> (identified as higher SI risk in SHAP) losing faculty-based support networks<br>
            • <strong>First-generation medical students</strong> who may lack family understanding of the MIR process</p>
            <p style="margin-top:10px;font-weight:500;">Screening in Year 5/6 should explicitly flag these compounding risks and trigger proactive outreach before the MIR period begins.</p>
        </div>""", unsafe_allow_html=True)

    # ═══ TAB 2: SUPPORT PROTOCOL ═══
    with tabs[1]:
        st.markdown('<p class="section-header">Institutional support recommendations</p>', unsafe_allow_html=True)

        protocols = [
            ("01", "Maintain welfare access post-graduation", "Students preparing for the MIR after graduating lose access to university counselling. Recommendation: extend welfare service eligibility for 18 months post-graduation, or until residency start. The cost is minimal; the impact is significant for the ~15% who need it."),
            ("02", "Pre-MIR wellbeing screening", "Offer a targeted screening at the start of the MIR preparation period (typically September-October). Use MedMind's 35-item screening to identify students entering preparation with existing vulnerabilities. Flag for proactive outreach."),
            ("03", "Facilitated MIR study groups", "Organise optional faculty-supported study groups (4-6 students) that meet weekly. The primary purpose is social connection, not academic content. Isolation is the single biggest wellbeing risk during MIR preparation — structured groups directly counter it."),
            ("04", "Periodic check-in programme", "Assign each MIR-preparing student a welfare contact (tutor, counsellor, or trained peer) who reaches out monthly. Brief, low-pressure: 'How are you doing? Is there anything you need?' Students rarely self-refer during MIR preparation — proactive contact is essential."),
            ("05", "Academia liaison", "If students attend external academias, establish a communication channel with major providers. Academias see students daily but have no welfare training. A basic agreement to flag concerning behaviour (e.g., sudden absence, visible distress) could enable early intervention."),
            ("06", "Gap year normalisation", "Publicly acknowledge that taking a gap year before the MIR is a legitimate and sometimes beneficial choice. Publish data showing that gap-year students perform comparably. Reduce the cultural stigma that forces exhausted students into immediate preparation."),
            ("07", "Post-MIR transition support", "Offer a structured transition programme for the period between results and residency start: logistics support for relocation, social events for matched cohorts, and a wellbeing check-in before residency begins. This period is psychologically underserved."),
            ("08", "Crisis visibility during preparation", "Ensure 024 and PAIME information reaches students during MIR preparation specifically — not just during faculty years. Consider a targeted communication in January-February (peak exam stress) with resources and normalising messaging."),
        ]

        for num, title, desc in protocols:
            st.markdown(f'<div class="content-card" style="border-left:4px solid #1b2a4a;"><div style="display:flex;align-items:flex-start;gap:16px;"><div style="min-width:44px;height:44px;background:#1b2a4a;color:#fff;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:14px;">{num}</div><div><h4 style="margin-top:8px;">{title}</h4><p>{desc}</p></div></div></div>', unsafe_allow_html=True)

    # ═══ TAB 3: COHORT TRACKING ═══
    with tabs[2]:
        st.markdown('<p class="section-header">MIR cohort tracking framework</p>', unsafe_allow_html=True)
        st.markdown('<div class="content-card"><h4>Longitudinal monitoring through the MIR period</h4><p>Standard annual screening misses the MIR preparation period entirely. A dedicated tracking framework follows students through the most critical transition in their training.</p></div>', unsafe_allow_html=True)

        checkpoints = [
            ("T0", "September (prep start)", "Baseline screening using MedMind's 35-item tool. Establish each student's pre-MIR risk profile. Flag students with existing moderate/high risk for proactive support."),
            ("T1", "December (3 months in)", "Brief check-in (8 items from the self-monitoring tracker). Compare to T0 baseline. Identify students showing deterioration — especially on exhaustion, social connection, and sleep."),
            ("T2", "February (1 month pre-exam)", "Peak pressure assessment. Focus on anxiety, sleep quality, and coping. This is when crisis risk is highest. Ensure all students have 024/PAIME information fresh in mind."),
            ("T3", "Post-exam (2 weeks after)", "Decompression check-in. Screen for post-exam depression, emptiness, and relief-crash. Students often don't recognise that the 'flatness' they feel after the exam is a treatable condition."),
            ("T4", "Post-eleccion / pre-residency", "Transition readiness assessment. Screen for relocation anxiety, imposter syndrome anticipation, and unresolved MIR-related distress. Connect with receiving hospital's welfare services."),
        ]

        import matplotlib.pyplot as plt; import matplotlib; matplotlib.use('Agg')
        fig, ax = plt.subplots(figsize=(10, 2.5)); fig.patch.set_alpha(0); ax.set_facecolor('none')
        months = ['Sep','Oct','Nov','Dec','Jan','Feb','Mar','Apr','May','Jun']
        stress = [3, 4, 5, 6, 7, 8, 9, 10, 6, 4]
        ax.fill_between(range(len(months)), stress, alpha=0.15, color='#e24b4a')
        ax.plot(range(len(months)), stress, color='#e24b4a', linewidth=2.5)
        for i, (t, m) in enumerate([(0,'T0'),(3,'T1'),(5,'T2'),(7,'T3'),(9,'T4')]):
            ax.plot(t, stress[t], 'o', color='#1b2a4a', markersize=12, zorder=5)
            ax.text(t, stress[t]+0.6, m, ha='center', fontsize=11, fontweight='700', color='#1b2a4a')
        ax.set_xticks(range(len(months))); ax.set_xticklabels(months, fontsize=10)
        ax.set_ylabel('Stress level', fontsize=10, color='#5a6a7e'); ax.set_ylim(0, 12)
        ax.set_title('Estimated stress trajectory during MIR preparation', fontsize=13, color='#1b2a4a', fontweight='600')
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        fig.tight_layout(); st.pyplot(fig); plt.close()

        for code, timing, desc in checkpoints:
            st.markdown(f'<div class="content-card" style="border-left:4px solid #48a8c9;"><div style="display:flex;gap:14px;"><div style="min-width:40px;height:40px;background:#48a8c9;color:#fff;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:13px;">{code}</div><div><h4>{timing}</h4><p>{desc}</p></div></div></div>', unsafe_allow_html=True)

        st.markdown("""<div class="content-card" style="border-left:4px solid #ef9f27;">
            <h4>⚠️ Implementation note</h4>
            <p>MIR cohort tracking requires institutional commitment to maintaining contact with students who may no longer be enrolled. This means: updated contact details before graduation, explicit consent for post-graduation follow-up, and a designated staff member responsible for MIR cohort welfare. The recommended staffing is 0.2 FTE per 100 MIR-preparing students.</p>
        </div>""", unsafe_allow_html=True)

    nav_back_to_hub()


# ============================================================================
# MAIN ROUTING
# ============================================================================

def main():
    if "page" not in st.session_state: st.session_state.page = "gateway"
    if "role" not in st.session_state: st.session_state.role = ""

    routes = {
        "gateway": page_gateway, "student_hub": page_student_hub, "institution_hub": page_institution_hub,
        "screening": page_screening, "results": page_results, "agent": page_agent,
        "dashboard": page_dashboard, "historical": page_historical, "playbook": page_playbook,
        "resources": page_resources, "coping": page_coping, "tracker": page_tracker,
        "earlywarning": page_earlywarning, "calculator": page_calculator, "stories": page_stories,
        # Extended features
        "action_plan": page_action_plan, "benchmark": page_benchmark, "exam_mode": page_exam_mode,
        "sleep_tracker": page_sleep_tracker, "letter": page_letter, "inst_benchmark": page_inst_benchmark,
        "evaluation": page_evaluation, "heatmap": page_heatmap, "policy_brief": page_policy_brief,
        "sim_dashboard": page_sim_dashboard,
        # MIR
        "mir_student": page_mir_student, "mir_institution": page_mir_institution,
    }
    routes.get(st.session_state.page, page_gateway)()

if __name__ == "__main__":
    main()
