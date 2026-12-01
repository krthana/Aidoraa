"""Custom dark-navy emergency operations center styling and accessible badges."""

from __future__ import annotations

from urllib.parse import quote

import streamlit as st

_LUCIDE_NAV_SVGS: tuple[str, ...] = (
    # 1. LayoutDashboard (Command Dashboard)
    '<rect width="7" height="9" x="3" y="3" rx="1"/><rect width="7" height="5" x="14" y="3" rx="1"/><rect width="7" height="9" x="14" y="12" rx="1"/><rect width="7" height="5" x="3" y="16" rx="1"/>',
    # 2. ScanEye (Image & Video Analysis)
    '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><circle cx="12" cy="12" r="1"/><path d="M18.944 12.33a1 1 0 0 0 0-.66 7.5 7.5 0 0 0-13.888 0 1 1 0 0 0 0 .66 7.5 7.5 0 0 0 13.888 0"/>',
    # 3. Network (Five Agentic AI Agents)
    '<rect x="16" y="16" width="6" height="6" rx="1"/><rect x="2" y="16" width="6" height="6" rx="1"/><rect x="9" y="2" width="6" height="6" rx="1"/><path d="M5 16v-3a1 1 0 0 1 1-1h12a1 1 0 0 1 1 1v3"/><path d="M12 12V8"/>',
    # 4. Map (Interactive Disaster Map)
    '<path d="M14.106 5.553a2 2 0 0 0 1.788 0l3.659-1.83A1 1 0 0 1 21 4.619v12.764a1 1 0 0 1-.553.894l-4.553 2.277a2 2 0 0 1-1.788 0l-4.212-2.106a2 2 0 0 0-1.788 0l-3.659 1.83A1 1 0 0 1 3 19.381V6.618a1 1 0 0 1 .553-.894l4.553-2.277a2 2 0 0 1 1.788 0z"/><path d="M15 5.764v15"/><path d="M9 3.236v15"/>',
    # 5. ShieldAlert (Damage & Priority)
    '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="M12 8v4"/><path d="M12 16h.01"/>',
    # 6. ClipboardList (Response Planner)
    '<rect width="8" height="4" x="8" y="2" rx="1" ry="1"/><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><path d="M12 11h4"/><path d="M12 16h4"/><path d="M8 11h.01"/><path d="M8 16h.01"/>',
    # 7. FileBarChart (Reports & Exports)
    '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="M8 18v-1"/><path d="M12 18v-6"/><path d="M16 18v-3"/>',
)


def _lucide_nav_css() -> str:
    """Build CSS mask rules mapping each sidebar navigation button to its Lucide SVG."""
    rules = []
    for idx, inner_svg in enumerate(_LUCIDE_NAV_SVGS, start=1):
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
            'fill="none" stroke="black" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round">{inner_svg}</svg>'
        )
        uri = f"url(\"data:image/svg+xml,{quote(svg)}\")"
        rules.append(
            f'section[data-testid="stSidebar"] div[role="radiogroup"] > label:nth-of-type({idx})::before '
            f'{{ -webkit-mask-image: {uri}; mask-image: {uri}; }}'
        )
    return "\n        ".join(rules)


def inject_dashboard_css() -> None:
    """Inject responsive, modern high-contrast dark navy command-center CSS."""
    css_template = """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

        /* Main application typography and dark navy polish */
        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', 'Segoe UI', system-ui, -apple-system, sans-serif;
        }
        .stApp {
            background: radial-gradient(circle at 18% 0%, #0E1F3D 0%, #070D19 48%, #050912 100%);
            color: #F1F5F9;
        }

        /* Hide Streamlit Deploy button and toolbar clutter */
        [data-testid="stAppDeployButton"],
        .stAppDeployButton,
        [data-testid="stDeployButton"] {
            display: none !important;
        }

        /* Futuristic dark navy sidebar with cyan accents */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #070E1E 0%, #0B1730 58%, #060C1A 100%);
            border-right: 1px solid rgba(34, 211, 238, 0.20);
            box-shadow: 6px 0 30px rgba(0, 0, 0, 0.45);
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.25rem;
            padding-left: 0.95rem;
            padding-right: 0.95rem;
        }
        .sidebar-brand-card {
            background: linear-gradient(135deg, rgba(34, 211, 238, 0.13) 0%, rgba(15, 29, 58, 0.92) 100%);
            border: 1px solid rgba(34, 211, 238, 0.34);
            border-radius: 14px;
            padding: 0.9rem 1rem;
            margin-bottom: 1rem;
            box-shadow: 0 8px 24px rgba(8, 145, 178, 0.16), inset 0 1px 0 rgba(165, 243, 252, 0.14);
        }
        .sidebar-brand-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
        }
        .sidebar-brand-title {
            font-size: 1.65rem;
            font-weight: 800;
            letter-spacing: 0.1em;
            background: linear-gradient(90deg, #F8FAFC 0%, #22D3EE 65%, #38BDF8 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
            line-height: 1.15;
        }
        .sidebar-live-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            color: #A5F3FC;
            background: rgba(34, 211, 238, 0.14);
            border: 1px solid rgba(34, 211, 238, 0.42);
            border-radius: 999px;
            padding: 0.18rem 0.55rem;
            white-space: nowrap;
        }
        .sidebar-live-dot {
            width: 6px;
            height: 6px;
            border-radius: 999px;
            background: #22D3EE;
            box-shadow: 0 0 8px #22D3EE;
        }
        .sidebar-brand-tagline {
            font-size: 0.88rem;
            color: #94A3B8;
            font-weight: 500;
            margin-top: 0.3rem;
        }
        .sidebar-nav-label {
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: #22D3EE;
            margin: 0.15rem 0 0.5rem 0.25rem;
        }

        /* Rounded rectangular navigation buttons with Lucide icons */
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            display: flex;
            flex-direction: column;
            gap: 0.42rem;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {
            display: flex !important;
            flex-direction: row !important;
            align-items: center !important;
            gap: 0.72rem !important;
            background: rgba(15, 27, 51, 0.72);
            border: 1px solid rgba(56, 189, 248, 0.15);
            border-radius: 12px;
            padding: 0.66rem 0.9rem !important;
            margin: 0 !important;
            width: 100%;
            cursor: pointer;
            box-sizing: border-box;
            transition: background 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease, transform 0.18s ease;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label::before {
            content: "";
            width: 19px;
            height: 19px;
            flex-shrink: 0;
            background-color: #7DD3FC;
            opacity: 0.78;
            -webkit-mask-repeat: no-repeat;
            mask-repeat: no-repeat;
            -webkit-mask-size: contain;
            mask-size: contain;
            -webkit-mask-position: center;
            mask-position: center;
            transition: background-color 0.18s ease, opacity 0.18s ease, filter 0.18s ease;
        }
        __LUCIDE_NAV_CSS__
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background: rgba(34, 211, 238, 0.10);
            border-color: rgba(34, 211, 238, 0.46);
            box-shadow: 0 4px 14px rgba(8, 145, 178, 0.16);
            transform: translateX(2px);
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover::before {
            background-color: #22D3EE;
            opacity: 1;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background: linear-gradient(90deg, rgba(34, 211, 238, 0.22) 0%, rgba(14, 165, 233, 0.09) 100%);
            border: 1px solid rgba(34, 211, 238, 0.78);
            box-shadow: 0 0 18px rgba(34, 211, 238, 0.24), inset 3px 0 0 #22D3EE;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked)::before {
            background-color: #22D3EE;
            opacity: 1;
            filter: drop-shadow(0 0 6px rgba(34, 211, 238, 0.65));
        }
        /* Hide the default radio circle so each item renders as a clean nav button */
        section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
            display: none !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label div[data-testid="stMarkdownContainer"] {
            margin: 0 !important;
            padding: 0 !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label p,
        section[data-testid="stSidebar"] div[role="radiogroup"] > label span {
            font-size: 1.02rem !important;
            font-weight: 600 !important;
            line-height: 1.3 !important;
            margin: 0 !important;
            color: #CBD5E1 !important;
            letter-spacing: 0.01em;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover p,
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover span {
            color: #F1F5F9 !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p,
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) span {
            color: #FFFFFF !important;
            font-weight: 700 !important;
        }

        /* Catchy hero header */
        .disaster-header {
            position: relative;
            background: linear-gradient(125deg, #0F1D36 0%, #172B4D 52%, #132145 100%);
            border: 1px solid rgba(56, 189, 248, 0.32);
            border-radius: 16px;
            padding: 1.25rem 1.55rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 12px 32px rgba(2, 12, 27, 0.45);
        }
        .disaster-header-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
        }
        .disaster-title {
            font-size: 2.15rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            background: linear-gradient(90deg, #FFFFFF 0%, #38BDF8 55%, #818CF8 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
            line-height: 1.1;
        }
        .hero-status-chip {
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: #38BDF8;
            background: rgba(56, 189, 248, 0.14);
            border: 1px solid rgba(56, 189, 248, 0.4);
            border-radius: 999px;
            padding: 0.3rem 0.85rem;
        }
        .disaster-tagline {
            font-size: 1.02rem;
            color: #BAE6FD;
            font-weight: 600;
            margin-top: 0.35rem;
        }

        /* Catchy KPI cards with subtle top glow and hover lift */
        .kpi-card {
            background: linear-gradient(160deg, #101E36 0%, #0C1629 100%);
            border: 1px solid #22385D;
            border-top: 3px solid #38BDF8;
            border-radius: 12px;
            padding: 1rem 1.1rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.28);
            transition: transform 0.18s ease, border-color 0.18s ease;
        }
        .kpi-card:hover {
            transform: translateY(-2px);
            border-color: #38BDF8;
        }
        .kpi-label {
            font-size: 0.84rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #94A3B8;
            font-weight: 700;
        }
        .kpi-value {
            font-size: 1.95rem;
            font-weight: 800;
            color: #F8FAFC;
            margin-top: 0.25rem;
        }
        .kpi-sub {
            font-size: 0.86rem;
            color: #CBD5E1;
            margin-top: 0.2rem;
        }

        /* Badges, banners, alerts, and primary buttons */
        .badge-critical {
            display: inline-block;
            background-color: rgba(239, 68, 68, 0.2);
            color: #FCA5A5;
            border: 1px solid #EF4444;
            border-radius: 6px;
            padding: 0.18rem 0.6rem;
            font-size: 0.82rem;
            font-weight: 700;
        }
        .badge-high {
            display: inline-block;
            background-color: rgba(249, 115, 22, 0.2);
            color: #FDBA74;
            border: 1px solid #F97316;
            border-radius: 6px;
            padding: 0.18rem 0.6rem;
            font-size: 0.82rem;
            font-weight: 700;
        }
        .badge-medium {
            display: inline-block;
            background-color: rgba(234, 179, 8, 0.2);
            color: #FDE047;
            border: 1px solid #EAB308;
            border-radius: 6px;
            padding: 0.18rem 0.6rem;
            font-size: 0.82rem;
            font-weight: 700;
        }
        .badge-low {
            display: inline-block;
            background-color: rgba(34, 197, 94, 0.2);
            color: #86EFAC;
            border: 1px solid #22C55E;
            border-radius: 6px;
            padding: 0.18rem 0.6rem;
            font-size: 0.82rem;
            font-weight: 700;
        }
        .demo-banner {
            background: linear-gradient(90deg, rgba(56, 189, 248, 0.14) 0%, rgba(99, 102, 241, 0.10) 100%);
            border: 1px solid rgba(56, 189, 248, 0.45);
            border-radius: 10px;
            padding: 0.72rem 1rem;
            color: #E0F2FE;
            font-size: 0.94rem;
            margin-bottom: 1.05rem;
        }
        .alert-card {
            background-color: #0F1A2E;
            border-left: 4px solid #EF4444;
            border-top: 1px solid #1E293B;
            border-right: 1px solid #1E293B;
            border-bottom: 1px solid #1E293B;
            border-radius: 8px;
            padding: 0.82rem 1.05rem;
            margin-bottom: 0.65rem;
        }
        .alert-card-high {
            border-left-color: #F97316;
        }
        div.stButton > button {
            border-radius: 10px;
            font-weight: 600;
            border: 1px solid rgba(56, 189, 248, 0.35);
            transition: all 0.18s ease;
        }
        div.stButton > button:hover {
            border-color: #38BDF8;
            box-shadow: 0 4px 14px rgba(56, 189, 248, 0.2);
        }
        </style>
        """
    st.markdown(
        css_template.replace("__LUCIDE_NAV_CSS__", _lucide_nav_css()),
        unsafe_allow_html=True,
    )


def priority_badge_html(level: str) -> str:
    """Return an accessible HTML badge with both text label and color border."""
    lvl = (level or "Low").strip().lower()
    if lvl == "critical":
        return '<span class="badge-critical">▲ CRITICAL</span>'
    if lvl == "high":
        return '<span class="badge-high">◆ HIGH</span>'
    if lvl == "medium":
        return '<span class="badge-medium">● MEDIUM</span>'
    return '<span class="badge-low">✓ LOW</span>'
