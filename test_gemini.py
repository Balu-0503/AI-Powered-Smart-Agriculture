
import os
from dotenv import load_dotenv
from google import genai

# Load the API key from .env
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found. Check your .env file."
    )

# Connect to Gemini
client = genai.Client(api_key=api_key)

try:
    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=(
            "A tomato plant has early blight. "
            "Give three general, non-chemical management "
            "and prevention recommendations. "
            "Do not invent pesticide dosages."
        ),
    )

    print("\nGemini API response:\n")
    print(response.text)

except Exception as error:
    print("\nGemini API test failed.")
    print("Error:", error)
