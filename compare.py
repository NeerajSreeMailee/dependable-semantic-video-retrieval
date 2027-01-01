"""Join the two unmodified top-one contact sheets in query order."""
import json
import sys
from pathlib import Path
from PIL import Image, ImageDraw


def compare(before, after, output):
    answers = [json.loads((folder / "answers.json").read_text()) for folder in (before, after)]
    if [a["id"] for a in answers[0]] != [a["id"] for a in answers[1]]:
        raise ValueError("Both searches must use the same question order")
    height = 350 * len(answers[0])
    result = Image.new("RGB", (970, height + 40), "#111827")
    draw = ImageDraw.Draw(result)
    for x, folder, label in [(0, before, "Frozen Stage 1"), (490, after, "Multi-scale Stage 2")]:
        with Image.open(folder / "contact.jpg") as sheet:
            if sheet.size != (480, height):
                raise ValueError("Unexpected contact sheet size")
            result.paste(sheet, (x, 40))
        draw.text((x+10, 7), label, font_size=21)
    result.save(output, quality=95)


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
