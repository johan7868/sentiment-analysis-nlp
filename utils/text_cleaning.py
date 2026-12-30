
import re
import string

def clean_text(text):

    # Convert text into lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# Test the function
review = "This Product is AMAZING!!! Visit www.google.com"

cleaned_review = clean_text(review)

print("Original Review:", review)
print("Cleaned Review:", cleaned_review)
