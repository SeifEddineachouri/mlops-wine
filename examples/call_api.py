import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description="Appeler la version de Wine servie localement")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    payload = Path(__file__).with_name("request.json").read_bytes()
    request = Request(f"{args.url.rstrip('/')}/predict", data=payload,
                      headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=10) as response:
        print(json.dumps(json.load(response), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
