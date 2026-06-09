import argparse
from pathlib import Path

import qrcode


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a QR code for a URL.")
    parser.add_argument("url", help="URL to encode, for example a GitHub repository URL.")
    parser.add_argument(
        "--out",
        default="github_qr.png",
        help="Output PNG path. Default: github_qr.png",
    )
    args = parser.parse_args()

    img = qrcode.make(args.url)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
