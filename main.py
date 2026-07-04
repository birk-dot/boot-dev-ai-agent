import os
import sys
from dotenv import load_dotenv
from google import genai
from google.genai import types
from prompts import system_prompt
import argparse
from functions.call_function import available_functions, call_function

def main():
    load_dotenv()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Gemini api key not found in environment")

    parser = argparse.ArgumentParser(description="Chatbot")
    parser.add_argument("user_prompt", type=str, help="User prompt")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    args = parser.parse_args()

    messages: list[types.Content] = [
       types.Content(role="user", parts=[types.Part(text=args.user_prompt)])
    ]

    client = genai.Client(api_key=api_key)

    for _ in range(20):
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=messages,
            config=types.GenerateContentConfig(
                tools=[available_functions],
                system_instruction=system_prompt,
            ),
        )

        if not resp.candidates:
            raise RuntimeError("Response has no candidates")

        for candidate in resp.candidates:
            messages.append(candidate.content)

        if args.verbose:
            if resp.usage_metadata:
                print(f"Prompt tokens: {resp.usage_metadata.prompt_token_count}")
                print(f"Response tokens: {resp.usage_metadata.candidates_token_count}")

        if resp.function_calls:
            for tool_call in resp.function_calls:
                result_message = call_function(tool_call, verbose=args.verbose)
                if not result_message.parts[0].function_response.response:
                    raise RuntimeError("Function call returned empty response")
                if args.verbose:
                    print(f"-> {result_message.parts[0].function_response.response}")
                messages.append(result_message)
        else:
            print("Final response:")
            print(resp.text)
            return

    print("Maximum iterations reached. Agent did not produce a final response.")
    sys.exit(1)

if __name__ == "__main__":
    main()
