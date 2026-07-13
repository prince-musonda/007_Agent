from openai import AsyncOpenAI
import asyncio
import os

Your_OPENAI_KEY = os.environ["ai_key"]
client = AsyncOpenAI(api_key=Your_OPENAI_KEY)


async def get_response(prompt: str):

    new_message = {"role": "user", "content": prompt}
    messages = [
        {
            "role": "system",
            "content": "you are a very stupid being. You are not intelligent. You so stupid that you are a dispointment to your own parents",
        }
    ]
    messages.append(new_message)
    response = await client.chat.completions.create(
        model="deepseek-v4-pro", messages=messages
    )

    return response.choices[0].message.content


async def main():
    prompts = [
        "Hello there, my name is Prince. Propose a game we can play. Buttle of wits",
        "Hello there. I am James. I wanna kill you for sleeping with my girlfirend",
        "Hello there, what do you like to do for fun?",
        "Hello sister, can you give me some advice of becoming good at deep learning and research, and electronics engineering. I wanna be a scientist,"
        "an engineer and a problem solve for real world pressing challenges",
    ]

    tasks = [get_response(prompt) for prompt in prompts]

    results = await asyncio.gather(*tasks, return_exceptions=True)

    for prompt, result in zip(prompts, results):
        print(f"> prompt:  {prompt}")
        print(result)
        print(
            "#####################################################################################\n"
        )


asyncio.run(main())
print("hello there, i am still runnung as my friend takes his time")
