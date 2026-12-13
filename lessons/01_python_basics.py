"""
Lesson 1: Python Basics using a Receipt!

Concepts you will learn here:
1. Variables (storing text and numbers)
2. Lists (storing multiple items in order)
3. Dictionaries (storing key-value pairs, like a receipt item)
4. Loops (repeating an action for every item)
5. Functions (reusable blocks of code)
"""

# 1. VARIABLES: Give a name to a piece of data
merchant = "Trader Joe's"      # String (text inside quotes)
tax_rate = 0.08                # Float (decimal number)
item_count = 3                 # Integer (whole number)

print(f"Receipt from: {merchant}")
print(f"Number of items: {item_count}")
print("-" * 30)

# 2. LISTS & DICTIONARIES:
# A dictionary {} holds labeled data (key: value).
# A list [] holds a collection of items in order.
receipt_items = [
    {"name": "Organic Milk 1 Gal", "price": 5.49},
    {"name": "Sourdough Bread", "price": 4.29},
    {"name": "Eggs (Dozen)", "price": 4.99},
]

# 3. LOOP: Go through each item one by one and add up the subtotal
subtotal = 0.0

for item in receipt_items:
    name = item["name"]
    price = item["price"]
    subtotal = subtotal + price
    print(f"  - {name}: ${price:.2f}")

# 4. FUNCTION: A reusable formula to calculate the final total with tax
def calculate_total(amount, rate):
    tax = amount * rate
    return amount + tax

final_total = calculate_total(subtotal, tax_rate)

print("-" * 30)
print(f"Subtotal: ${subtotal:.2f}")
print(f"Total (with 8% tax): ${final_total:.2f}")
