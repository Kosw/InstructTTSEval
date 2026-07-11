import os
import sys
from google import genai

def main():
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    api_key = os.environ.get("GENAI_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: GENAI_API_KEY or GEMINI_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)
        
    client = genai.Client(api_key=api_key)
    
    print("Listing available models:")
    try:
        for model in client.models.list():
            print(f"Model name: {model.name}")
    except Exception as e:
        print(f"Error listing models: {e}", file=sys.stderr)

if __name__ == "__main__":
    main()
