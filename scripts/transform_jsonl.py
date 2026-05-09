"""
Convert JSONL files from OpenAI image_url + string-content format to
leap-finetune vlm_sft format:
  - All message content becomes a list of typed items
  - image_url base64 data URLs are extracted to PNG files
  - image_url type becomes {"type": "image", "image": "<abs-path>"}

Run once before uploading to Modal:
    python scripts/transform_jsonl.py
"""
import base64
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
IMAGES_DIR.mkdir(exist_ok=True)

JSONL_FILES = [
    "train.jsonl", "eval.jsonl", "holdout.jsonl",
    "train_v2.jsonl", "eval_v2.jsonl", "holdout_v2.jsonl",
]


def _content_to_list(content, img_prefix: str) -> list:
    """Normalise a message content value to a list of typed items."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}]

    if not isinstance(content, list):
        raise ValueError(f"Unexpected content type: {type(content)}")

    result = []
    for item in content:
        if item.get("type") == "image_url":
            url = item["image_url"]["url"]
            # data:image/png;base64,<b64>
            if url.startswith("data:"):
                header, b64data = url.split(",", 1)
                ext = header.split(";")[0].split("/")[-1]  # png / jpeg
                img_bytes = base64.b64decode(b64data)
                digest = hashlib.md5(img_bytes).hexdigest()[:12]
                fname = f"{img_prefix}_{digest}.{ext}"
                fpath = IMAGES_DIR / fname
                if not fpath.exists():
                    fpath.write_bytes(img_bytes)
                # Store relative filename only — image_root prepended at training time
                result.append({"type": "image", "image": fname})
            else:
                # Plain URL — keep as-is but switch to image type
                result.append({"type": "image", "image": url})
        else:
            result.append(item)
    return result


def transform_file(src: pathlib.Path, dst: pathlib.Path) -> tuple[int, int]:
    samples_in = samples_out = 0
    with src.open() as fin, dst.open("w") as fout:
        for line_no, line in enumerate(fin):
            line = line.strip()
            if not line:
                continue
            samples_in += 1
            sample = json.loads(line)
            messages = sample.get("messages", [])
            for msg in messages:
                prefix = f"{src.stem}_l{line_no}_{msg['role']}"
                msg["content"] = _content_to_list(msg["content"], prefix)
            fout.write(json.dumps(sample) + "\n")
            samples_out += 1
    return samples_in, samples_out


def main():
    for fname in JSONL_FILES:
        src = DATA_DIR / fname
        if not src.exists():
            print(f"  skip {fname} (not found)")
            continue
        dst = DATA_DIR / (src.stem + "_vlm.jsonl")
        n_in, n_out = transform_file(src, dst)
        # Replace original with transformed
        dst.replace(src)
        print(f"  {fname}: {n_in} samples → {n_out} written, images → {IMAGES_DIR}")

    img_count = len(list(IMAGES_DIR.glob("*")))
    print(f"\nDone. {img_count} image files in {IMAGES_DIR}")


if __name__ == "__main__":
    main()
