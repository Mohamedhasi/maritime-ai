'''import os
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("❌ Error: GOOGLE_API_KEY not found in environment variables.")
else:
    try:
        genai.configure(api_key=api_key)
        
        print("\n🔎 Checking available models for your API key...\n")
        
        print(f"{'Model Name':<30} | {'Version':<10} | {'Methods'}")
        print("-" * 70)
        
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                print(f"{m.name:<30} | {m.version:<10} | Generate")
                
        print("-" * 70)
        
    except Exception as e:
        print(f"Error accessing API: {e}")'''