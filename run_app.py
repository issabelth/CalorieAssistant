"""Uruchamia aplikację Streamlit jako zwykły skrypt Pythona.

W Visual Studio to plik startowy projektu: naciśnij F5 (działa też debugowanie —
punkty przerwania w core.py i w app_pages/).
Odpowiednik polecenia:  python -m streamlit run streamlit_app.py

Jeśli skrypt zostanie uruchomiony interpreterem bez Streamlita (np. globalnym
Pythonem), uruchomi się ponownie przez .venv projektu.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")

if __name__ == "__main__":
    try:
        from streamlit.web import cli
    except ImportError:
        if VENV_PYTHON.is_file() and Path(sys.executable).resolve() != VENV_PYTHON.resolve():
            print(f"Brak Streamlita w {sys.executable} — uruchamiam przez {VENV_PYTHON}")
            print("Wskazówka: wybierz środowisko .venv w Visual Studio, żeby działało debugowanie.")
            sys.exit(subprocess.call([str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]]))
        sys.exit("Brak pakietu streamlit. Zainstaluj zależności: "
                 "python -m pip install -r requirements.txt")

    sys.argv = ["streamlit", "run", str(ROOT / "streamlit_app.py"),
                "--browser.gatherUsageStats=false", *sys.argv[1:]]
    sys.exit(cli.main())
