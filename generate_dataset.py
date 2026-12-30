
import pandas as pd

positive_reviews = [
    "I love this product",
    "This product is amazing",
    "Excellent quality and great performance",
    "I am very happy with this purchase",
    "Highly recommended product",
    "The quality is outstanding",
    "This is the best product",
    "Very useful and helpful",
    "Amazing experience",
    "I really like this product"
]

negative_reviews = [
    "I hate this product",
    "This product is terrible",
    "Very poor quality",
    "I am disappointed with this purchase",
    "Not recommended at all",
    "The quality is very bad",
    "Worst product ever",
    "Completely useless product",
    "Very frustrating experience",
    "I do not like this product"
]

neutral_reviews = [
    "The product is okay",
    "This product is available online",
    "The package contains one item",
    "The product comes in three colors",
    "It is an average product",
    "The product has basic features",
    "I received the product today",
    "The product is available in the market",
    "It has a standard design",
    "The product weighs one kilogram"
]

data = []

for i in range(10):
    for review in positive_reviews:
        data.append([review, "positive"])

    for review in negative_reviews:
        data.append([review, "negative"])

    for review in neutral_reviews:
        data.append([review, "neutral"])

df = pd.DataFrame(data, columns=["text", "sentiment"])

df.to_csv("dataset/sentiment_dataset.csv", index=False)

print("Dataset created successfully!")
print(df["sentiment"].value_counts())
print("Total Reviews:", len(df))
