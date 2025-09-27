import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

try:
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel('gemini-1.5-flash')
    response = model.generate_content("Give a one-sentence career tip.")
    print("\n✅ API Success! Response:", response.text)
except Exception as e:
    print("\n❌ API Failure!")
    print(f"Full Error Message: {e}") 
# Look closely at the 'Full Error Message'—it usually tells you exactly why the key failed (e.g., INVALID_API_KEY).