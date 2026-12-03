"""Create contact sheets and inspect encoded video, without regenerating outcomes."""

import imageio.v2 as imageio
from PIL import Image, ImageDraw

from neurorun.common import ROOT, write_json


def main():
    pages = sorted((ROOT / "tmp/pdfs").glob("report-*.png"))
    sheet = Image.new("RGB", (1600, 1250), "#b9c6cd")
    draw = ImageDraw.Draw(sheet)
    for i, path in enumerate(pages):
        image = Image.open(path).convert("RGB")
        image.thumbnail((380, 565))
        x, y = (i % 4) * 400 + 10, (i // 4) * 625 + 35
        sheet.paste(image, (x, y))
        draw.text((x, y - 22), f"Page {i + 1}", fill="black")
    sheet.save(ROOT / "tmp/pdfs/contact.png")
    reader = imageio.get_reader(ROOT / "reports/demo.mp4")
    metadata = reader.get_meta_data()
    frames = reader.count_frames()
    for seconds in (16, 68, 78):
        image = Image.fromarray(reader.get_data(int(seconds * metadata["fps"])))
        image.save(ROOT / "reports/screenshots" / f"demo_{seconds}s.png")
    reader.close()
    write_json(
        ROOT / "reports/artifact_check.json",
        {
            "pdf_rendered_pages": len(pages),
            "video_frames": frames,
            "video_duration": metadata["duration"],
            "video_fps": metadata["fps"],
            "video_size": metadata["size"],
            "codec": metadata["codec"],
            "source": "Decoded rendered PDF and encoded MP4; not merely generation metadata",
        },
    )
    print(
        f"PDF {len(pages)} rendered pages; video {metadata['duration']}s / {frames} decoded frames"
    )


if __name__ == "__main__":
    main()
