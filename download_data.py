from pathlib import Path
from urllib.request import urlretrieve


ECG_URL = "https://raw.githubusercontent.com/scipy/dataset-ecg/main/ecg.dat"


def main() -> None:
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    target = data_dir / "ecg.dat"
    if target.exists():
        print(f"Already exists: {target}")
        return
    print(f"Downloading {ECG_URL}")
    urlretrieve(ECG_URL, target)
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
