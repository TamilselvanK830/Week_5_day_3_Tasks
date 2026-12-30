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

TOKEN_BUDGET = {
    "system": 500,
    "history": 3000,
    "context": 2000,
    "output": 1000
}

class Conversation:

    def __init__(self, system_prompt, window_size=5):

        self.system_prompt = system_prompt
        self.window_size = window_size

        self.summary = ""
        self.turns = []

        self.context = ""

    def count_tokens(self, text):

        if not text:
            return 0

        result = client.models.count_tokens(
            model=MODEL,
            contents=text
        )

        return result.total_tokens or 0

    def history_tokens(self):

        total = self.count_tokens(self.summary)

        for turn in self.turns:
            total += self.count_tokens(turn["user"])
            total += self.count_tokens(turn["assistant"])

        return total

    def check_budget(self, history_text, context_text, output_limit):

        system_tokens = self.count_tokens(self.system_prompt)
        history_count = self.count_tokens(history_text)
        context_tokens = self.count_tokens(context_text)

        print("\nTOKEN BUDGET CHECK")

        print(
            f"System: {system_tokens}/{TOKEN_BUDGET['system']}"
        )

        print(
            f"History: {history_count}/{TOKEN_BUDGET['history']}"
        )

        print(
            f"Context: {context_tokens}/{TOKEN_BUDGET['context']}"
        )

        print(
            f"Output: {output_limit}/{TOKEN_BUDGET['output']}"
        )

        if system_tokens > TOKEN_BUDGET["system"]:
            raise ValueError("System token budget exceeded.")

        if history_count > TOKEN_BUDGET["history"]:
            raise ValueError("History token budget exceeded.")

        if context_tokens > TOKEN_BUDGET["context"]:
            raise ValueError("Context token budget exceeded.")

        if output_limit > TOKEN_BUDGET["output"]:
            raise ValueError("Output token budget exceeded.")

        print("Token budget check passed!")

    def build_history(self):

        history = []

        if self.summary:

            history.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            text="Previous conversation summary: "
                            + self.summary
                        )
                    ]
                )
            )

        for turn in self.turns:

            history.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part(text=turn["user"])
                    ]
                )
            )

            history.append(
                types.Content(
                    role="model",
                    parts=[
                        types.Part(text=turn["assistant"])
                    ]
                )
            )

        return history

    def summarise_old_turns(self):

        if len(self.turns) <= self.window_size:
            return

        old_turns = self.turns[:-self.window_size]

        print("\nSUMMARISATION STARTED")

        old_text = ""

        if self.summary:
            old_text += "Previous summary:\n" + self.summary + "\n"

        for index, turn in enumerate(old_turns, start=1):

            old_text += (
                f"User: {turn['user']}\n"
                f"Assistant: {turn['assistant']}\n"
            )

        prompt = (
            "Summarise the following older conversation turns. "
            "Preserve important facts such as names, order IDs, "
            "dates, preferences and decisions. Do not invent facts.\n\n"
            + old_text
        )

        self.check_budget(
            prompt,
            "",
            500
        )

        for attempt in range(1, 4):

            try:

                print("Summary API attempt:", attempt)

                response = client.models.generate_content(
                    model=MODEL,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=(
                            "You are a conversation summarisation assistant. "
                            "Preserve all important information accurately."
                        ),
                        max_output_tokens=500
                    )
                )

                self.summary = response.text

                self.turns = self.turns[-self.window_size:]

                print("\nSummary created successfully!")
                print("Summary:", self.summary)

                return

            except Exception as error:

                if "503" in str(error) or "UNAVAILABLE" in str(error):

                    if attempt < 3:
                        wait_time = attempt * 3

                        print(
                            f"Gemini busy. Retrying in {wait_time} seconds..."
                        )

                        time.sleep(wait_time)

                    else:
                        raise

                else:
                    raise

    def send_message(self, user_message):

        self.turns.append({
            "user": user_message,
            "assistant": ""
        })

        history_before = self.history_tokens()

        print("\nHistory before trimming:", history_before)

        if history_before > 2000:

            print("\nHistory exceeded 2000 tokens.")

            self.summarise_old_turns()

        
        elif len(self.turns) > self.window_size:

            print("\nApplying sliding window.")

            self.summarise_old_turns()

        history = self.build_history()

        history_text = "\n".join(
            part.text
            for content in history
            for part in content.parts
        )

        if self.context:
            history_text += "\n" + self.context

        self.check_budget(
            history_text,
            self.context,
            TOKEN_BUDGET["output"]
        )

        for attempt in range(1, 4):

            try:

                print("Gemini API attempt:", attempt)

                response = client.models.generate_content(
                    model=MODEL,
                    contents=history + [
                        types.Content(
                            role="user",
                            parts=[
                                types.Part(text=user_message)
                            ]
                        )
                    ],
                    config=types.GenerateContentConfig(
                        system_instruction=self.system_prompt,
                        max_output_tokens=TOKEN_BUDGET["output"]
                    )
                )

                answer = response.text

                self.turns[-1]["assistant"] = answer

                return answer

            except Exception as error:

                if "503" in str(error) or "UNAVAILABLE" in str(error):

                    if attempt < 3:

                        wait_time = attempt * 3

                        print(
                            f"Gemini busy. Retrying in {wait_time} seconds..."
                        )

                        time.sleep(wait_time)

                    else:
                        raise

                else:
                    raise

    def save(self, filename):

        data = {
            "system_prompt": self.system_prompt,
            "summary": self.summary,
            "window_size": self.window_size,
            "turns": self.turns
        }

        with open(filename, "w", encoding="utf-8") as file:

            json.dump(
                data,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\nConversation saved successfully!")

    def load(self, filename):

        with open(filename, "r", encoding="utf-8") as file:

            data = json.load(file)

        self.system_prompt = data["system_prompt"]
        self.summary = data["summary"]
        self.window_size = data["window_size"]
        self.turns = data["turns"]

        print("\nConversation loaded successfully!")

print("=" * 60)
print("SLIDING WINDOW, SUMMARY AND TOKEN BUDGET")
print("=" * 60)

conversation = Conversation(
    system_prompt=(
        "You are a helpful assistant. Remember important "
        "information from the conversation. Answer briefly."
    ),
    window_size=5
)

questions = [
    "My name is Arun. My order ID is ORD-7842. Remember these facts."
]

for i in range(2, 21):

    questions.append(
        f"Conversation turn {i}: "
        f"Please remember this project update. "
        f"I am working on Generative AI using Python. "
        f"This is update number {i}. "
        f"Explain briefly how I can improve this project."
    )

for turn_number, question in enumerate(questions, start=1):

    print("\n" + "=" * 60)
    print("TURN:", turn_number)
    print("=" * 60)

    print("User:", question)

    before_tokens = conversation.history_tokens()

    answer = conversation.send_message(question)

    print("\nAssistant:", answer)

    after_tokens = conversation.history_tokens()

    print("\nTurn:", turn_number)
    print("History tokens before trimming:", before_tokens)
    print("History tokens after trimming:", after_tokens)
print("\n" + "=" * 60)
print("IMPORTANT FACT MEMORY TEST")
print("=" * 60)

print("Saved Summary:")
print(conversation.summary)

verification_question = (
    "What is my name and what is my order ID? "
    "Answer using the earlier conversation."
)

answer = conversation.send_message(verification_question)

print("\nMemory Verification Answer:")
print(answer)

print("\n" + "=" * 60)
print("SAVE AND LOAD CONVERSATION")
print("=" * 60)

conversation.save("conversation.json")

loaded_conversation = Conversation(
    "Temporary system prompt"
)

loaded_conversation.load("conversation.json")
print("\nLoaded Summary:")
print(loaded_conversation.summary)
print("\nLoaded History Token Count:")
print(loaded_conversation.history_tokens())