import os
import sys
import json
import argparse
from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from prompts import system_prompt
from call_function import available_functions, call_function

MAX_ITERATIONS = 20

def main():
    parser = argparse.ArgumentParser(description="AI Agent CLI")
    parser.add_argument("user_prompt", type=str, help="User prompt")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")    
    args = parser.parse_args()

    load_dotenv()
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if api_key is None:
        raise RuntimeError("OPENROUTER_API_KEY environment variable not found. "
                           "Please add it to your .env file.")
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key,)

    messages: list[ChatCompletionMessageParam] = [{"role": "system", "content": system_prompt}, {"role": "user", "content": args.user_prompt}]
    
    if args.verbose:    
        print(f"User prompt: {args.user_prompt}")
    generate_content(client, messages, args.verbose)

def generate_content(client: OpenAI, messages: list[ChatCompletionMessageParam], verbose: bool) -> None:
    for _ in range(MAX_ITERATIONS):    
        response = client.chat.completions.create(model="openrouter/free",messages=messages,tools=available_functions,)
    
        if response.usage is None:
            raise RuntimeError("API request failed: response usage metadata is missing.")    

        if verbose:
            print(f"Prompt tokens: {response.usage.prompt_tokens}")
            print(f"Response tokens: {response.usage.completion_tokens}")

        message = response.choices[0].message
        messages.append(message)

        if message.tool_calls:
            for tool_call in message.tool_calls:
                result_message = call_function(tool_call, verbose=verbose)
                if not result_message.get("content"):
                    raise RuntimeError(f"Function {tool_call.function.name} returned empty content")
                if verbose:
                    print(f"-> {result_message['content']}")
                messages.append(result_message)
        else:
            print(f"Final response:\n{message.content}")
            return
    print(f"Error: Reached maximum of {MAX_ITERATIONS} iterations without a final response.")
    sys.exit(1)

if __name__ == "__main__":
    main()
