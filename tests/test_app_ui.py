"""End-to-end Streamlit AppTest verification across all 7 AIDORA modules."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_all_seven_modules_render_without_exception():
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    # Navigate across all 7 modules via the sidebar radio
    pages = [
        "1. Command Dashboard",
        "2. Image & Video Analysis",
        "3. Five Agentic AI Agents",
        "4. Interactive Disaster Map",
        "5. Damage & Priority Assessment",
        "6. Emergency Response Planner",
        "7. Reports & Exports",
    ]

    for page in pages:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"Exception on page: {page}"

    # Verify interactive Agentic AI pipeline button on Module 3
    at.sidebar.radio[0].set_value("3. Five Agentic AI Agents").run()
    run_btn = [b for b in at.button if "Run 5-Agent Coordination Pipeline" in b.label][0]
    run_btn.click().run()
    assert not at.exception
    assert len(at.dataframe) >= 1

    # Verify Human-in-the-Loop approval gate on Module 6
    at.sidebar.radio[0].set_value("6. Emergency Response Planner").run()
    assert not at.exception
    # Approve Dispatch button should start disabled until checkbox is checked
    approve_btns = [b for b in at.button if b.label == "Approve Dispatch"]
    assert len(approve_btns) > 0
    assert approve_btns[0].disabled is True

    # Check the verification checkbox, then click Approve Dispatch
    at.checkbox[0].set_value(True).run()
    approve_btns = [b for b in at.button if b.label == "Approve Dispatch"]
    assert approve_btns[0].disabled is False
    approve_btns[0].click().run()
    assert not at.exception
    assert any("APPROVED" in s.value for s in at.success)

    # Verify Reports & Exports save button on Module 7
    at.sidebar.radio[0].set_value("7. Reports & Exports").run()
    save_btn = [b for b in at.button if "Save Incident Snapshot" in b.label][0]
    save_btn.click().run()
    assert not at.exception
