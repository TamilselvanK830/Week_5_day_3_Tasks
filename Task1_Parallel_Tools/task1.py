import os
import json
import time
import asyncio
from google import genai
from google.genai import types

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY is not set.")

client = genai.Client(api_key=api_key)

MODEL = "gemini-3.5-flash-lite"

orders = {
    "1001": {"status": "Shipped", "product": "Laptop"},
    "1002": {"status": "Processing", "product": "Mobile"}
}

customers = {
    "5": {"name": "Tamil", "email": "tamil@example.com"}
}

async def get_order_status(order_id):
    await asyncio.sleep(1)

    if order_id not in orders:
        raise ValueError(f"Order {order_id} not found")

    return orders[order_id]

async def get_customer_details(customer_id):
    await asyncio.sleep(1)

    if customer_id not in customers:
        raise ValueError(f"Customer {customer_id} not found")

    return customers[customer_id]

get_order_tool = types.FunctionDeclaration(
    name="get_order_status",
    description="Get the status of an order",
    parameters={
        "type": "OBJECT",
        "properties": {
            "order_id": {"type": "STRING"}
        }
    }
)

get_customer_tool = types.FunctionDeclaration(
    name="get_customer_details",
    description="Get customer details",
    parameters={
        "type": "OBJECT",
        "properties": {
            "customer_id": {"type": "STRING"}
        }
    }
)
unknown_tool = types.FunctionDeclaration(
    name="get_unknown_tool",
    description="An unsupported tool used to test error handling",
    parameters={
        "type": "OBJECT",
        "properties": {}
    }
)

tool = types.Tool(
    function_declarations=[
        get_order_tool,
        get_customer_tool,
        unknown_tool
    ]
)

async def execute_tool(name, arguments):

    try:
        if name == "get_order_status":

            if "order_id" not in arguments:
                raise ValueError("Missing required argument: order_id")

            return await get_order_status(
                arguments["order_id"]
            )

        elif name == "get_customer_details":

            if "customer_id" not in arguments:
                raise ValueError("Missing required argument: customer_id")

            return await get_customer_details(
                arguments["customer_id"]
            )

        else:
            raise ValueError(f"Unknown tool: {name}")

    except Exception as error:
        return {"error": str(error)}

async def ask_gemini(prompt, allowed_tools=None):

    function_config = types.FunctionCallingConfig(
        mode="ANY",
        allowed_function_names=allowed_tools
    )

    response = await asyncio.to_thread(
        client.models.generate_content,
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[tool],
            tool_config=types.ToolConfig(
                function_calling_config=function_config
            ),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            )
        )
    )

    return response

async def process_response(response, original_prompt):

    function_calls = response.function_calls or []

    if not function_calls:
        print("No function calls returned.")
        print(response.text)
        return

    print("Tool calls in one round:", len(function_calls))

    results = await asyncio.gather(
        *[
            execute_tool(call.name, call.args or {})
            for call in function_calls
        ]
    )

    response_parts = []

    for index, (call, result) in enumerate(zip(function_calls, results)):

        call_id = call.id or f"local_call_{index + 1}"

        print("\nTool call ID:", call_id)
        print("Result:", json.dumps(result, indent=4))
        function_response = types.FunctionResponse(
            id=call.id,
            name=call.name,
            response=result
        )

        response_parts.append(
            types.Part(function_response=function_response)
        )

    model_content = response.candidates[0].content

    final_response = await asyncio.to_thread(
        client.models.generate_content,
        model=MODEL,
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part(text=original_prompt)
                ]
            ),
            model_content,
            types.Content(
                role="user",
                parts=response_parts
            )
        ]
    )

    print("\nFinal Assistant Message:")
    print(final_response.text)

async def test_error_cases():

    print("\n" + "=" * 55)
    print("FOUR ERROR HANDLING TESTS")
    print("=" * 55)

    test_cases = [
        {
            "name": "Unknown order",
            "prompt": (
                "Call get_order_status with order_id 9999. "
                "If the tool reports an error, apologize and "
                "ask the customer for the correct order ID."
            ),
            "allowed": ["get_order_status"]
        },
        {
            "name": "Unknown customer",
            "prompt": (
                "Call get_customer_details with customer_id 999. "
                "If the tool reports an error, explain that the "
                "customer was not found."
            ),
            "allowed": ["get_customer_details"]
        },
        {
            "name": "Invalid argument",
            "prompt": (
                "Call get_order_status with an empty arguments "
                "object. Do not provide an order_id. "
                "If the tool reports an error, explain which "
                "argument is missing."
            ),
            "allowed": ["get_order_status"]
        },
        {
            "name": "Unknown tool",
            "prompt": (
                "Call get_unknown_tool with an empty arguments "
                "object. If the tool reports an error, explain "
                "that the requested tool is unavailable."
            ),
            "allowed": ["get_unknown_tool"]
        }
    ]

    for case in test_cases:

        print("\n" + "-" * 55)
        print("TEST:", case["name"])
        print("-" * 55)
        if case["name"] == "Invalid argument":
            print("Testing missing argument directly...")

            result = await execute_tool(
                "get_order_status",
                {}
            )

            print("Result:", json.dumps(result, indent=4))
            print("Invalid argument test completed.")
            continue
        try:
            response = await ask_gemini(
                case["prompt"],
                case["allowed"]
            )

            await process_response(
                response,
                case["prompt"]
            )

        except Exception as error:
            print("Test failed:", str(error))

async def main():

    print("=" * 55)
    print("PARALLEL TOOLS AND ERROR HANDLING")
    print("=" * 55)

    prompt = (
        "Status of orders 1001 and 1002 and customer 5. "
        "Use the appropriate tools to get all three results."
    )

    response = await ask_gemini(
        prompt,
        ["get_order_status", "get_customer_details"]
    )

    print("\nMAIN PARALLEL TOOL EXECUTION")

    await process_response(
        response,
        prompt
    )
    await test_error_cases()
if __name__ == "__main__":
    asyncio.run(main())