"""Inspect an MIE wheel and source archive without installing or extracting either."""

import json
import sys
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

ASSETS = "mie/studio/assets/"
NOTICES = ("LICENSE.txt", "third-party-notices.txt")
REVIEWED = {
    "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF",
    "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def check_file(name: str, size: int) -> None:
    path = PurePosixPath(name)
    require(not path.is_absolute() and ".." not in path.parts, f"Unsafe archive path: {name}")
    require(
        path.suffix.lower()
        not in {".gguf", ".bin", ".onnx", ".pt", ".pth", ".ckpt", ".safetensors"}
        and not {".venv", "examples", "data", "node_modules", "test_tmp"}.intersection(path.parts)
        and not path.name.startswith(".env")
        and path.suffix.lower() not in {".sqlite", ".sqlite3", ".db", ".key"}
        and size < 10_000_000,
        f"Review unexpected release file: {name}",
    )


def check_release(folder: Path) -> None:
    (wheel,) = folder.glob("*.whl")
    (source,) = folder.glob("*.tar.gz")
    with zipfile.ZipFile(wheel) as package, tarfile.open(source) as sdist:
        for entry in package.infolist():
            check_file(entry.filename, entry.file_size)
        for member in sdist:
            check_file(member.name, member.size)
        (metadata,) = (name for name in package.namelist() if name.endswith(".dist-info/METADATA"))
        headers = BytesParser().parsebytes(package.read(metadata))
        require(headers["License-Expression"] == "Apache-2.0", "Check wheel licence metadata")
        text = {}
        for filename in NOTICES:
            name = ASSETS + filename
            require("src/" + name in headers.get_all("License-File", []), f"Undeclared {filename}")
            raw = package.read(name)
            receipt = package.read(metadata.removesuffix("METADATA") + "licenses/src/" + name)
            (item,) = (m for m in sdist.getmembers() if m.name.endswith("/src/" + name))
            require(item.isfile(), f"Expected a regular notice file for {name}")
            require(raw == receipt == sdist.extractfile(item).read(), f"Inconsistent {filename}")
            text[filename] = raw.decode("utf-8")
        require("END OF TERMS AND CONDITIONS" in text["LICENSE.txt"], "Incomplete Apache licence")
        credits = text["third-party-notices.txt"]
        for credit in ("Lucide Icons and Contributors", "Cole Bemis", "ISC License", "MIT License"):
            require(credit in credits, f"Missing icon credit: {credit}")
        catalog = json.loads(package.read("mie/resources/catalog/models.json"))
        for model in catalog["models"]:
            if not model["files"]:
                continue
            origin = model["source_url"]
            require(
                origin in REVIEWED
                and model["licence_spdx"] == "Apache-2.0"
                and model["licence_url"] == origin + "/blob/main/LICENSE"
                and model["licence_url"] in credits
                and all(
                    f["url"].startswith(origin + "/resolve/") and f.get("sha256")
                    for f in model["files"]
                ),
                f"Review download source, terms and notices for {model['model_id']}",
            )
    print(f"Release checks passed for {wheel.name} and {source.name}")


if __name__ == "__main__":
    check_release(Path(sys.argv[1]))
