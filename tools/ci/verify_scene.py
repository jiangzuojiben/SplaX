"""Check the exported blank project's hero and ground, excluding browser/system UI."""

import sys
from PIL import Image


def check_scene(image):
    # Simulator screenshots can retain the device orientation. Sample around
    # the optical center, not the corners with the score, controls or status.
    rgb = image.convert("RGB")
    w, h = rgb.size
    if min(w, h) < 200:
        raise ValueError(f"invalid screenshot size {w}x{h}")
    radius = min(w, h) // 4
    center = rgb.crop((w // 2 - radius, h // 2 - radius,
                       w // 2 + radius, h // 2 + radius)).resize((100, 100))
    hero = ground = 0
    for r, g, b in center.get_flattened_data():
        hero += b > 150 and b > g + 25 and g > r + 45
        ground += 15 < r < 125 and r <= g < b < 155
    print(f"Scene center {w}x{h}: cyan hero={hero}, dark ground={ground} of 10000")
    if hero < 100 or ground < 1000:
        raise ValueError("missing cyan hero or ground in SplaXSmoke")


if __name__ == "__main__":
    with Image.open(sys.argv[1]) as screenshot:
        check_scene(screenshot)
