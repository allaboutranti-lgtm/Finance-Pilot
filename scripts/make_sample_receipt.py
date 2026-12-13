"""Generate a crisp sample receipt PNG for testing Finance Pilot's Vision AI."""

from pathlib import Path
from PIL import Image, ImageDraw

out_path = Path(__file__).parent.parent / "data" / "sample_receipt.png"

img = Image.new("RGB", (440, 480), "white")
draw = ImageDraw.Draw(img)
lines = [
    "GREEN VALLEY MARKET",
    "123 Main St, Austin TX",
    "Date: 2026-12-12",
    "----------------------------------",
    "Bananas Organic 2lb          $2.49",
    "Almond Milk 64oz             $4.29",
    "Greek Yogurt 32oz            $5.99",
    "Espresso Roast Beans        $12.50",
    "----------------------------------",
    "Subtotal                    $25.27",
    "Tax (8.25%)                  $2.08",
    "TOTAL                       $27.35",
    "----------------------------------",
    "VISA **** 4821    APPROVED",
    "Thank you for shopping!",
]
for i, line in enumerate(lines):
    draw.text((24, 24 + i * 28), line, fill="black")

img.save(out_path)
print(f"Saved sample receipt to {out_path}")
