import pandas as pd
import random
import os
from datetime import datetime, timedelta

# Create data folder
os.makedirs("data", exist_ok=True)

# Product names
products = [
    "Samsung Galaxy S24",
    "iPhone 16",
    "OnePlus 13",
    "Sony Headphones",
    "JBL Earbuds"
]

# Customer review examples
reviews = {
    5: [
        "Excellent product! Amazing quality.",
        "Very happy with the purchase.",
        "Delivery was fast and packaging was perfect.",
        "Worth every rupee. Highly recommended.",
        "Superb performance and battery life."
    ],
    4: [
        "Good product with decent quality.",
        "Nice design and good performance.",
        "Delivery was good but packaging could improve.",
        "Value for money.",
        "Happy with the product overall."
    ],
    3: [
        "Average product. Nothing special.",
        "Quality is okay but price is high.",
        "Product works fine but delivery was late.",
        "Not bad, not great.",
        "Some features are good, others need improvement."
    ],
    2: [
        "Poor battery life and disappointing performance.",
        "Product quality is below expectations.",
        "Delivery was delayed and packaging was damaged.",
        "Too expensive for this quality.",
        "Not satisfied with the purchase."
    ],
    1: [
        "Worst product. Completely disappointed.",
        "Very poor quality. Waste of money.",
        "Product stopped working after two days.",
        "Terrible customer service.",
        "Absolutely not recommended."
    ]
}

# Generate 100 reviews
data = []

for i in range(1, 101):

    rating = random.randint(1, 5)

    review = random.choice(reviews[rating])

    product = random.choice(products)

    review_date = datetime.now() - timedelta(
        days=random.randint(1, 365)
    )

    data.append({
        "review_id": i,
        "product": product,
        "rating": rating,
        "review_text": review,
        "review_date": review_date.strftime("%Y-%m-%d")
    })

# Create DataFrame
df = pd.DataFrame(data)

# Save CSV file
df.to_csv("data/product_reviews.csv", index=False)

print("SUCCESS!")
print("100 customer reviews generated.")
print("File saved: data/product_reviews.csv")
