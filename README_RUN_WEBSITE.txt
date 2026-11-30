CAB FLOW WEBSITE — QUICK START

1. Extract CAB_FLOW_WEBSITE_ONLY.zip (do not run from inside the ZIP).
2. Install Python 3.12 64-bit if needed:
   https://www.python.org/downloads/release/python-31210/
   On Windows installer, tick “Add Python to PATH”.
3. Open the extracted Cab_Flow_Website_Only folder.
4. Double-click START_CAB_FLOW.bat.
5. The first run installs dependencies; it may take a few minutes.
6. Browser opens at http://localhost:8501. If it does not, enter that URL manually.

IMPORTANT: Python 3.15 is not supported by this setup because some packages
may not have prebuilt Windows wheels for it. The launcher specifically uses
Python 3.12 and will recreate a virtual environment if it detects an incompatible
Python version. Dependency installation is restricted to binary wheels to avoid
requiring Visual Studio build tools.

To stop: close the Cab Flow API and Website terminal windows.

Troubleshooting:
- If installation fails, check internet and confirm Python 3.12 is installed.
- If a previous failed .venv exists, the launcher removes it when it is not Python 3.12.
- Do not delete the models/ or cleaned_cab_data.csv files; they are used by the website.
