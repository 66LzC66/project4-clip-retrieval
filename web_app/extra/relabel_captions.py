"""手工为 web_app/extra/images 的图片补写英文描述（caption）。

Picsum 的图片没有自带文字，caption 只能人工看图写。
用法：python extra/relabel_captions.py   （读取本文件里的 BLURBS，写回 records.json）
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records.json"

# id -> 英文描述（what is in the picture）
BLURBS: dict[str, str] = {
    "0": "a silver laptop on a wooden desk with a cup of coffee",
    "1": "a person typing on a laptop at a wooden table",
    "2": "a laptop on a desk next to a coffee cup and a phone",
    "3": "a person working on a laptop with a phone in hand",
    "4": "two people working together at a wooden desk",
    "5": "a person typing on a laptop at a wooden desk",
    "6": "an open laptop on a desk in a cafe",
    "7": "a cafe table with coffee, a bottle and a bag",
    "8": "a laptop on a wooden desk beside a notebook and coffee",
    "9": "a laptop on a wooden table with a glass of water",
    "10": "green hills and a forest under a blue sky",
    "11": "a river winding through green forest and hills",
    "12": "a sandy beach with rocks in the foreground",
    "13": "a rocky coast with blue sea and green cliffs",
    "14": "rocky shoreline and the ocean under a pale sky",
    "15": "a small waterfall in a rocky forest stream",
    "16": "calm blue sea and rocks along the shore",
    "17": "a narrow path through a green forest",
    "18": "tall grass in a field on a sunny day",
    "19": "a mossy rock in a green forest",
    "20": "a desk with design sketches and a laptop",
    "21": "a white high heel shoe in front of a red curtain",
    "22": "a person walking across a city street",
    "23": "forks arranged in a row in black and white",
    "24": "an open book with blank pages",
    "25": "pink flowers blooming on branches in the sunlight",
    "26": "a flat lay of gadgets and accessories on a dark table",
    "27": "a person standing by the water on a sandy beach",
    "28": "green trees and a rocky stream in the mountains",
    "29": "snow covered mountain peaks under a cloudy sky",
    "30": "a red mug with printed text on a wooden table",
    "31": "a person's feet held up against a dark background",
    "32": "a white wall with marks and a wooden bench in front",
    "33": "tall grass in a field at sunset",
    "34": "an old red wooden door beside a stone wall and plants",
    "35": "a close up of a spiky orange flower",
    "36": "a collection of devices and papers arranged on a wall",
    "37": "a view of the sea with trees and a rocky coast",
    "38": "white clouds in a blue sky",
    "39": "a vinyl record player in black and white",
    "40": "a close up of a cat's nose and white fur",
    "41": "blue water droplets on a dark surface",
    "42": "a wooden table in a bright room with chairs",
    "43": "a city skyline with bridges and tall buildings in black and white",
    "44": "a misty view over a city and hills",
    "45": "old blue trucks parked side by side",
    "46": "an open dry landscape with brown hills under a blue sky",
    "47": "a pier extending into the sea in black and white",
    "48": "an open laptop on a wooden desk in a bright room",
    "49": "white buildings on a hillside by the sea",
    "50": "a sailboat on the water near a wooden pier",
    "51": "waves breaking on a beach in black and white",
    "52": "a wooden boardwalk leading to the sea",
    "53": "a light beam in the dark blue sky",
    "54": "white clouds above a green mountain peak",
    "55": "a yellow flower on a wooden surface in sunlight",
    "56": "blurry colored lights bokeh",
    "57": "a narrow street between old buildings",
    "58": "a white lighthouse on a rocky hill in black and white",
    "59": "a wooden fence along a field at sunset",
    "60": "a modern kitchen with cabinets and a sink",
    "61": "a hilltop town in black and white",
    "62": "a mountain landscape at sunset",
    "63": "a white cup of coffee on a red surface",
    "64": "a woman with sunglasses standing in a field",
    "65": "a woman's hair in warm sunset light",
    "66": "green hills under a cloudy sky",
    "67": "a forested valley in black and white",
    "68": "a wooden boardwalk with a flag at dusk",
    "69": "railroad tracks through a green forest",
    "70": "trees in a field under a pale sky",
    "71": "a chair in a dry field near the sea",
    "72": "dry grass in black and white",
    "73": "a sleeping child wrapped in a blanket",
    "74": "a boat on blue water with a city skyline",
    "75": "white flowers and green leaves",
    "76": "a green bicycle leaning against a turquoise and wooden wall",
    "77": "wooden piers leading to a small pavilion on a lake",
    "78": "an old wooden door in a stone wall",
    "79": "a dark mountain under a cloudy sky in black and white",
    "80": "a pine cone in black and white",
    "81": "a green forest with tall trees in the sunlight",
    "82": "pink blossoms on branches",
    "83": "a dark treeline of conifer trees at dusk",
    "84": "a bridge lit up at night",
    "85": "a truck driving through a desert landscape",
    "87": "a bench on a wooden dock by the sea, black and white",
    "88": "a truck on the highway, aerial black and white",
    "89": "tall green grass in a field",
    "90": "white flowers hanging from branches",
    "91": "a person holding a camera in black and white",
    "92": "shells on a blurry sandy beach at sunset",
    "93": "a grassy field with trees at dusk",
    "94": "a wooden fence by a field at sunset",
    "95": "purple trees in the fog",
    "96": "a dark object on a reflective dark surface",
    "98": "blurry grass in warm light",
    "99": "an old wooden cart wheel in black and white",
}


def main() -> None:
    records = json.loads(RECORDS.read_text(encoding="utf-8"))
    changed = 0
    for rec in records:
        blurb = BLURBS.get(rec["id"])
        if not blurb:
            continue
        author = (rec.get("author") or "").strip()
        rec["caption"] = f"{blurb} Photo by {author} (Unsplash)."
        rec["headline"] = f"Picsum photo #{rec['id']} — {blurb[:40]}"
        changed += 1
    RECORDS.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"updated {changed} captions")


if __name__ == "__main__":
    main()
