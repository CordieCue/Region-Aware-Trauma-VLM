"""A folder of images -> a gallery_manifest.jsonl, so run_trauma.py --gallery-dir judges them (2026-10-23).

    python images_manifest.py <image folder> <manifest folder | .../gallery_manifest.jsonl>
    HF_HUB_OFFLINE=1 python run_trauma.py --gallery-dir <manifest folder> --gt none --out <results>

One casualty per folder: images directly in <image folder> are one casualty (named after the folder); images in
its subfolders are one casualty per subfolder. Every image is used as it is (Sapiens2 regions + Qwen per region),
so person crops like the rover's (images/sent_to_dgx) match what the model was trained on; whole frames work, but
the person is then small. The images stay where they are: the manifest holds their absolute paths."""
import json
import sys
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    root, out = Path(sys.argv[1]).expanduser().resolve(), Path(sys.argv[2]).expanduser().resolve()
    manifest = out if out.suffix == ".jsonl" else out / "gallery_manifest.jsonl"   # a folder or the file itself
    out = manifest.parent
    inside = root in out.parents                     # the manifest folder inside the image folder: not its images
    imgs = sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTS and not (inside and out in p.parents))
    if not imgs:
        raise SystemExit(f"no images in {root}")
    out.mkdir(parents=True, exist_ok=True)
    count = {}
    with open(manifest, "w") as f:
        for p in imgs:
            vid = root.name if p.parent == root else p.relative_to(root).parts[0]
            n = count[vid] = count.get(vid, -1) + 1
            f.write(json.dumps({"video_id": vid, "frame_index": n, "image": str(p)}) + "\n")
    for vid, n in sorted(count.items()):
        print(f"{vid}: {n + 1} image(s)")
    print(f"-> {manifest}")
    if manifest.name != "gallery_manifest.jsonl":
        print("!! run_trauma.py --gallery-dir reads <dir>/gallery_manifest.jsonl: name it that")


if __name__ == "__main__":
    main()
