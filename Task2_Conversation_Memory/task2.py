import os
import json
import time
from google import genai
from google.genai import types

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is not set.")

client = genai.Client(api_key=api_key)

MODEL = "gemini-3.5-flash-lite"

print("=" * 60)
print("PART 1: STATELESS TEST")
print("=" * 60)

response1 = client.models.generate_content(
    model=MODEL,
    contents="My name is Arun."
)

print("\nFirst API Call:")
print(response1.text)

response2 = client.models.generate_content(
    model=MODEL,
    contents="What is my name?"
)

print("\nSecond API Call (without history):")
print(response2.text)

class Conversation:

    def __init__(self, system_prompt):

        self.messages = [
            {
                "role": "system",
                "content": system_prompt
            }
        ]

    def add_message(self, role, content):

        self.messages.append({
            "role": role,
            "content": content
        })

    def get_gemini_history(self):

        history = []

        for message in self.messages:

            if message["role"] == "system":
                continue

            if message["role"] == "user":
                role = "user"
            else:
                role = "model"

            history.append(
                types.Content(
                    role=role,
                    parts=[
                        types.Part(text=message["content"])
                    ]
                )
            )

        return history

    def count_history_tokens(self):

        count_contents = [
            types.Content(
                role="user",
                parts=[
                    types.Part(text=self.messages[0]["content"])
                ]
            )
        ]

        count_contents.extend(self.get_gemini_history())

        result = client.models.count_tokens(
            model=MODEL,
            contents=count_contents
        )

        return result.total_tokens

    def send_message(self, user_message):

        self.add_message("user", user_message)

        history = self.get_gemini_history()

        for attempt in range(1, 4):

            try:

                print(f"Gemini API attempt: {attempt}")

                response = client.models.generate_content(
                    model=MODEL,
                    contents=history,
                    config=types.GenerateContentConfig(
                        system_instruction=self.messages[0]["content"]
                    )
                )

                assistant_message = response.text

                self.add_message("assistant", assistant_message)

                return assistant_message

            except Exception as error:

                if "503" in str(error) or "UNAVAILABLE" in str(error):

                    if attempt < 3:

                        wait_time = attempt * 3

                        print(
                            f"Gemini is busy. Retrying in {wait_time} seconds..."
                        )

                        time.sleep(wait_time)

                    else:
                        raise

                else:
                    raise

    def save(self, filename):

        with open(filename, "w", encoding="utf-8") as file:

            json.dump(
                self.messages,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\nConversation saved successfully!")

    def load(self, filename):

        with open(filename, "r", encoding="utf-8") as file:

            self.messages = json.load(file)

        print("\nConversation loaded successfully!")

print("\n" + "=" * 60)
print("PART 2: CONVERSATION MEMORY")
print("=" * 60)

conversation = Conversation(
    "You are a helpful assistant. Remember all information "
    "provided earlier in this conversation."
)

questions = [
    "My name is Arun.",
    "I am 25 years old.",
    "I live in Chennai.",
    "My favorite programming language is Python.",
    "I am learning Generative AI.",
    "What is my name, age, city, favorite programming language, "
    "and what am I learning?"
]

for turn, question in enumerate(questions, start=1):

    print("\n" + "-" * 60)
    print("TURN:", turn)

    print("User:", question)

    answer = conversation.send_message(question)

    print("Assistant:", answer)

    token_count = conversation.count_history_tokens()

    print("History Token Count:", token_count)

print("\n" + "=" * 60)
print("PART 3: SAVE AND LOAD CONVERSATION")
print("=" * 60)

conversation.save("conversation.json")

loaded_conversation = Conversation(
    "You are a helpful assistant."
)

loaded_conversation.load("conversation.json")

print("\nLoaded Conversation Messages:")

for message in loaded_conversation.messages:

    print(message["role"].upper() + ":", message["content"])

print(
    "\nLoaded History Token Count:",
    loaded_conversation.count_history_tokens()
)
