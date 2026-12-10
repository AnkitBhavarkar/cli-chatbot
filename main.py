
import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load API key
load_dotenv(override=True)
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key missing!")

client = genai.Client(api_key=api_key)

MODEL = "gemini-3.5-flash-lite"

# System Prompt
SYSTEM_PROMPT = """
You are a helpful AI assistant.
Answer in simple English.
Keep answers clear and beginner-friendly.
If the user asks a technical question, give an example.
"""

# Paid-tier pricing per 1 million tokens (USD)
INPUT_PRICE = 0.30
OUTPUT_PRICE = 2.50

print("Gemini Chatbot Started!")
print("Normal mode: type your message")
print("JSON mode: start your message with /json")
print("Type 'exit' to stop.\n")
print("hello Ankit your first project is working ")

while True:
    user_input = input("You: ").strip()

    if user_input.lower() == "exit":
        print("Chatbot closed.")
        break

    if not user_input:
        continue

    try:
        # JSON mode
        if user_input.startswith("/json"):
            prompt = user_input.replace("/json", "", 1).strip()

            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json"
                )
            )

            print("\nGemini JSON:")
            data = json.loads(response.text)
            print(json.dumps(data, indent=2))

            usage = response.usage_metadata

        # Normal streaming mode
        else:
            print("\nGemini: ", end="", flush=True)

            stream = client.models.generate_content_stream(
                model=MODEL,
                contents=user_input,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT
                )
            )

            usage = None

            for chunk in stream:
                if chunk.text:
                    print(chunk.text, end="", flush=True)

                if chunk.usage_metadata:
                    usage = chunk.usage_metadata

            print()

        # Token and cost counter
        if usage:
            input_tokens = usage.prompt_token_count or 0
            output_tokens = usage.candidates_token_count or 0

            input_cost = (input_tokens / 1_000_000) * INPUT_PRICE
            output_cost = (output_tokens / 1_000_000) * OUTPUT_PRICE

            total_cost = input_cost + output_cost

            print("\n--- Usage Report ---")
            print("Input tokens:", input_tokens)
            print("Output tokens:", output_tokens)
            print("Total tokens:", usage.total_token_count)
            print(f"Estimated paid-tier cost: ${total_cost:.8f}")
        else:
            print("\nUsage metadata not available for this response.")

        print("\n" + "-" * 40 + "\n")

    except Exception as error:
        print("\nError:", error)
