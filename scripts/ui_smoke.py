"""Render the Streamlit UI headlessly and report exceptions (no browser needed)."""
from streamlit.testing.v1 import AppTest

at = AppTest.from_file("../ui/app.py", default_timeout=90).run()
print("exceptions:", [e.value for e in at.exception] or "none")
print("tabs:", [t.label for t in at.tabs])
print("sidebar:", [m.value for m in at.sidebar.markdown][:6])
print("dataframes rendered:", len(at.dataframe))
raise SystemExit(1 if at.exception else 0)
