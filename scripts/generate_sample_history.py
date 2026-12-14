"""
Generate a realistic 6-month personal finance history CSV (Jul–Dec 2026)
so learners can immediately experience Time-Series Forecasting, Isolation Forest
anomaly detection, and grocery item price-inflation tracking.
"""

from pathlib import Path
import numpy as np
import pandas as pd

OUT_PATH = Path(__file__).parent.parent / "data" / "sample_history.csv"


def generate_six_month_history(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []

    months = [
        (2026, 7),
        (2026, 8),
        (2026, 9),
        (2026, 10),
        (2026, 11),
        (2026, 12),
    ]

    for idx, (year, month) in enumerate(months):
        # 1. Start-of-month recurring bills & subscriptions (creates realistic monthly periodicity!)
        rows.append((f"{year}-{month:02d}-02", "City Electric Co", "Monthly Electricity Bill", round(88 + idx * 3.5 + rng.uniform(-5, 5), 2), "Utilities"))
        rows.append((f"{year}-{month:02d}-03", "Comcast Xfinity", "Home Fiber Internet Bill", 74.99, "Utilities"))
        rows.append((f"{year}-{month:02d}-04", "Netflix", "Monthly Streaming Subscription", 15.99, "Subscriptions"))
        rows.append((f"{year}-{month:02d}-05", "Spotify", "Premium Music Plan", 11.99, "Subscriptions"))
        rows.append((f"{year}-{month:02d}-06", "Planet Fitness", "Monthly Gym Membership", 24.99, "Health"))

        # 2. Weekly groceries (with gradual milk price creep: $5.29 -> $6.59!)
        milk_price = round(5.29 + idx * 0.26, 2)
        for day in [3, 10, 17, 24]:
            if month == 12 and day > 12:
                continue
            rows.append((f"{year}-{month:02d}-{day:02d}", "Trader Joe's", "Organic Milk 1 Gal", milk_price, "Groceries"))
            rows.append((f"{year}-{month:02d}-{day:02d}", "Trader Joe's", "Weekly Produce and Staples", round(rng.uniform(34, 52), 2), "Groceries"))

        # 3. Coffee & dining out (twice a week)
        for day in [5, 9, 14, 19, 23, 27]:
            if month == 12 and day > 12:
                continue
            if day % 2 == 1:
                rows.append((f"{year}-{month:02d}-{day:02d}", "Blue Bottle Coffee", "Iced Oat Latte", round(rng.uniform(5.50, 6.75), 2), "Dining"))
            else:
                rows.append((f"{year}-{month:02d}-{day:02d}", "Chipotle", "Chicken Burrito Bowl", round(rng.uniform(12.50, 16.50), 2), "Dining"))

        # 4. Transport & fuel (twice a month)
        for day in [8, 21]:
            if month == 12 and day > 12:
                continue
            rows.append((f"{year}-{month:02d}-{day:02d}", "Shell Gas", "Unleaded Fuel 10 gal", round(rng.uniform(36, 46), 2), "Transport"))

        # 5. Occasional shopping & entertainment
        if month < 12:
            rows.append((f"{year}-{month:02d}-15", "Amazon.com", "Household Supplies", round(rng.uniform(22, 48), 2), "Shopping"))
            rows.append((f"{year}-{month:02d}-22", "AMC Theatres", "Movie Tickets", round(rng.uniform(26, 36), 2), "Entertainment"))

    # 6. Inject 3 realistic spending anomalies so Isolation Forest has real spikes to catch!
    rows.append(("2026-08-19", "Jiffy Lube", "Emergency Brake & Tire Repair", 285.00, "Transport"))
    rows.append(("2026-10-26", "Whole Foods Market", "Holiday Party Catering Haul", 189.50, "Groceries"))
    rows.append(("2026-11-28", "Best Buy", "Noise Cancelling Headphones", 249.99, "Shopping"))

    df = pd.DataFrame(rows, columns=["date", "merchant", "item", "amount", "category"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


if __name__ == "__main__":
    hist_df = generate_six_month_history()
    hist_df.to_csv(OUT_PATH, index=False)
    print(f"Generated {len(hist_df)} rows across {hist_df['date'].min()} to {hist_df['date'].max()} -> {OUT_PATH}")
