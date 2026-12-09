import streamlit as st


APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;500;600;700;800&display=swap');

:root {
    --primary-blue: #3b82f6;
    --primary-violet: #6d5dfc;
    --primary-cyan: #14b8ef;
    --text-dark: #17233c;
    --text-muted: #64748b;
    --line: #e3eaff;
}

html, body, [class*="css"] {
    font-family: 'Nunito', 'Segoe UI', sans-serif !important;
}

.stApp,
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #f8fafc 0%, #f3f7ff 58%, #fff7fc 100%) !important;
}

[data-testid="stHeader"] {
    background: rgba(255, 255, 255, 0.82) !important;
    border-bottom: 1px solid #edf0f7;
}

[data-testid="stHeader"] [data-testid="stToolbar"] {
    right: 1rem;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.8rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: var(--text-dark) !important;
}

h1 {
    font-size: 2.35rem;
    font-weight: 800;
    letter-spacing: -0.03em;
}

.app-hero {
    position: relative;
    overflow: hidden;
    margin-bottom: 1.15rem;
    padding: 1.35rem 1.5rem;
    border: 1px solid #dfe6f3;
    border-radius: 22px;
    background: linear-gradient(100deg, rgba(246, 248, 255, 0.98), rgba(246, 240, 255, 0.96));
    box-shadow: 0 12px 30px rgba(76, 92, 154, 0.08);
}

.app-hero::after {
    content: '';
    position: absolute;
    right: -55px;
    bottom: -95px;
    width: 230px;
    height: 230px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(20, 184, 239, 0.14), rgba(109, 93, 252, 0.02) 65%, transparent 70%);
}

.hero-kicker {
    color: #6d5dfc;
    font-size: 0.76rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 0.35rem;
}

.hero-title {
    color: var(--text-dark);
    font-size: 2.15rem;
    font-weight: 800;
    line-height: 1.15;
    margin: 0;
}

.hero-title span {
    background: linear-gradient(90deg, #5964f2, #b64bf2);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}

.intro {
    color: var(--text-muted);
    font-size: 0.98rem;
    margin-top: 0.45rem;
}

.section-label {
    color: #5658cf;
    font-size: 0.78rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    border-bottom: 1px solid #dfe4f5;
    padding-bottom: 0.55rem;
    margin: 0.35rem 0 1rem;
}

[data-testid="stForm"] {
    background: rgba(255, 255, 255, 0.96);
    border: 1px solid #dfe6f3;
    border-radius: 18px;
    padding: 1.15rem 1.25rem 0.75rem;
    box-shadow: 0 10px 28px rgba(56, 72, 122, 0.07);
}

[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label {
    color: #4a5568 !important;
    font-weight: 700;
}

/* Khung viền đen chỉ áp dụng cho ô nhập liệu */
[data-testid="stTextInput"] [data-baseweb="input"] > div,
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stNumberInputContainer"],
[data-testid="stDateInput"] [data-baseweb="input"] > div {
    background: #fff8df !important;
    border: 2px solid #111111 !important;
    border-radius: 10px !important;
    box-shadow: none !important;
}

[data-testid="stTextInput"] input,
[data-testid="stSelectbox"] input,
[data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input {
    color: #16392f !important;
    -webkit-text-fill-color: #16392f !important;
    background: #fff8df !important;
}

[data-testid="stNumberInput"] button {
    color: #111111 !important;
    background: #ffe28a !important;
    border: none !important;
}

div[data-testid="stButton"] > button,
div[data-testid="stFormSubmitButton"] > button {
    min-height: 2.75rem;
    border: 0;
    border-radius: 10px;
    font-weight: 800;
    background: linear-gradient(100deg, #5f5cf1, #1eaee8);
    color: #ffffff !important;
    box-shadow: 0 8px 18px rgba(79, 92, 220, 0.18);
}

div[data-testid="stButton"] > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background: linear-gradient(100deg, #5047dc, #0f9fd3);
    color: #ffffff !important;
}

[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e1e7f2;
    border-radius: 16px;
    padding: 1rem;
    box-shadow: 0 8px 22px rgba(56, 72, 122, 0.06);
}

[data-testid="stMetricLabel"] {
    color: var(--text-muted) !important;
}

[data-testid="stMetricValue"] {
    color: #4f46e5 !important;
    font-weight: 800;
}

.side-title {
    color: var(--text-dark);
    font-size: 1.25rem;
    font-weight: 800;
    margin: 0.15rem 0 0.45rem;
}

.model-meta {
    color: #111111 !important;
    opacity: 1 !important;
    line-height: 1.6;
}

.small-note,
.stCaption {
    color: var(--text-muted) !important;
    line-height: 1.55;
}

.result {
    background: linear-gradient(115deg, #eef0ff, #dff8ff);
    color: var(--text-dark);
    border: 1px solid #cfdaf5;
    border-radius: 18px;
    padding: 1.35rem 1.5rem;
    margin: 0.5rem 0 1rem;
}

.result-label {
    color: #6255d9;
    text-transform: uppercase;
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.12em;
}

.result-score {
    color: #17233c;
    font-size: 3.55rem;
    line-height: 1.1;
    font-weight: 800;
}

.result-note {
    color: #53627b;
    font-size: 0.86rem;
}

.risk-badge {
    display: inline-flex;
    margin: 0.55rem 0;
    padding: 0.42rem 0.75rem;
    border: 1px solid;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 800;
}

.risk-safe { color: #166534; background: #dcfce7; border-color: #86efac; }
.risk-watch { color: #92400e; background: #fff7c2; border-color: #fde047; }
.risk-high { color: #991b1b; background: #fee2e2; border-color: #fca5a5; }

[data-testid="stAlertContent"] p,
[data-testid="stAlertContent"] div,
[data-testid="stAlertContent"] span {
    color: #ffd84d !important;
}

.history-caption {
    color: #111111 !important;
    font-size: 0.875rem;
    line-height: 1.55;
}

@media (max-width: 900px) {
    [data-testid="stHorizontalBlock"]:has([data-testid="stForm"]) {
        flex-direction: column;
    }

    [data-testid="stHorizontalBlock"]:has([data-testid="stForm"]) > [data-testid="stColumn"] {
        flex: 1 1 100% !important;
        width: 100% !important;
        min-width: 100% !important;
    }
}

@media (max-width: 700px) {
    .block-container { padding: 1rem 1rem 2rem; }
    .app-hero { border-radius: 16px; padding: 1.1rem; }
    .hero-title { font-size: 1.65rem; }
}

/* Thêm CSS tùy chỉnh cho expander SHAP */
[data-testid="stExpander"] {
    color: #111111 !important;
}

[data-testid="stExpander"] p,
[data-testid="stExpander"] div,
[data-testid="stExpander"] span,
[data-testid="stExpander"] strong,
[data-testid="stExpander"] li,
[data-testid="stExpander"] td,
[data-testid="stExpander"] th {
    color: #111111 !important;
}
</style>
"""


def apply_app_styles():
    st.markdown(APP_CSS, unsafe_allow_html=True)


def render_app_header():
    st.markdown(
        """
        <div class="app-hero">
            <div class="hero-kicker">Dự đoán học tập</div>
            <div class="hero-title">Ứng dụng quản lý và <span>dự đoán điểm của học sinh</span>!</div>
            <div class="intro">Khám phá tiềm năng điểm Toán từ hồ sơ học tập và kết quả các môn đã biết.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
