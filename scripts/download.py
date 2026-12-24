"""Fetch the CMU Keystroke Dynamics Benchmark Data Set into data/.

Killourhy & Maxion (2009). The data is not redistributed here; it is
downloaded from the authors' page each time.
"""

import pathlib
import urllib.request

URL = "https://www.cs.cmu.edu/~keystroke/DSL-StrongPasswordData.csv"
OUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "DSL-StrongPasswordData.csv"


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    if OUT.exists():
        print(f"already have {OUT}")
        return
    print(f"downloading {URL}")
    # Download beside OUT and rename, so a broken download is never taken for the data.
    part = OUT.with_name(OUT.name + ".part")
    urllib.request.urlretrieve(URL, part)
    part.replace(OUT)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
