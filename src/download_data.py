"""تنزيل Online Retail dataset الكامل من UCI.

التشغيل:
    python -m src.download_data

بعد التنزيل، الـ file بيبقى في data/raw/Online Retail.xlsx، وكل الأوامر بتقرأ منه
لو موجود، وإلا بترجع للـ sample الصغير المرفوع في الريبو.
"""
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    target = RAW_DIR / "Online Retail.xlsx"
    if target.exists():
        print("already downloaded:", target)
        return
    print("downloading from UCI ...")
    with urlopen(URL, timeout=120) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(RAW_DIR)
    print("saved to", RAW_DIR)


if __name__ == "__main__":
    main()
