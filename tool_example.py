from openai import AsyncOpenAI
import asyncio
from tqdm.asyncio import tqdm_asyncio
import json
import os

YOUR_OPENAI_KEY = os.getenv("AI_KEY")

calculator_tool_definition = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Perform basic arithmetic operations",
        "parameters": {
            "type": "object",
            "properties": {
                "operator": {
                    "type": "string",
                    "description": "arithmetic operation to perform",
                    "enum": ["add", "subtract", "multiply", "divide"],
                },
                "first_number": {
                    "type": "number",
                    "description": "first number for the calculation",
                },
                "second_number": {
                    "type": "number",
                    "description": "second number for the calculation",
                },
            },
            "required": ["operator", "first_number", "second_number"],
        },
    },
}


def calculator(operator: str, first_number: float, second_number: float):

    print(f"calculating: operator {operator} on {first_number} and {second_number}")
    if operator == "add":
        return first_number + second_number
    elif operator == "subtract":
        return first_number - second_number
    elif operator == "multiply":
        return first_number * second_number
    elif operator == "divide":
        if second_number == 0:
            raise ValueError("can not divide by zero")
        else:
            return first_number / second_number
    else:
        raise ValueError(f"unsupported operator: {operator}")


client = AsyncOpenAI(api_key=YOUR_OPENAI_KEY)

available_tools = [calculator_tool_definition]


async def ask_question(question: str):
    messages = [{"role": "user", "content": question}]
    model_response = await client.chat.completions.create(
        model="deepseek-v4-pro",
        messages=messages,
        tools=available_tools,
    )

    model_reponse = model_response.choices[0].message

    messages.append(
        {
            "role": "assistant",
            "content": model_reponse.content,
            "tool_calls": model_reponse.tool_calls,
        }
    )

    if model_reponse.tool_calls:
        for tool_call in model_reponse.tool_calls:
            function_name = tool_call.function.name
            function_arg = json.loads(tool_call.function.arguments)

            if function_name == "calculator":
                results = calculator(**function_arg)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": str(results),
                    }
                )
    final_model_response = await client.chat.completions.create(
        model="deepseek-v4-pro", messages=messages
    )

    return {"final_response": final_model_response.choices[0].message.content}


tasks = [
    ask_question("what is the capital of france?"),
    ask_question("what is 7855 x 5783"),
]


async def run_tasks():
    return await tqdm_asyncio.gather(*tasks)


results = asyncio.run(run_tasks())

for result in results:
    print()
    print(result)
