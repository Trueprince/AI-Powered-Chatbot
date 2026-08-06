import os

ASSETS_DIR = os.path.dirname(os.path.abspath(__file__))


def _read_asset(name: str) -> str:
    with open(os.path.join(ASSETS_DIR, name), "r", encoding="utf-8") as f:
        return f.read()


IMG_B64 = _read_asset("header_icon.b64").strip()
IMG_URI = f"data:image/jpeg;base64,{IMG_B64}"
CSS = _read_asset("styles.css")
