# Week 5 Day 3 – LLM Application Development

## Tasks Completed

### Task 1 – Parallel Tools and Error Handling
- Executed multiple tools in parallel using asyncio.
- Handled tool errors and invalid arguments.

### Task 2 – Conversation Memory
- Tested stateless LLM behavior.
- Implemented conversation history.
- Saved and loaded conversation history using JSON.

### Task 3 – Sliding Window, Summary and Budget
- Implemented sliding window memory.
- Added conversation summarization.
- Managed token budgets.

### Task 4 – FastAPI Routes and Pydantic Models
- Created FastAPI GET and POST routes.
- Implemented Pydantic request and response models.
- Tested API validation using Swagger UI.

## Technologies Used
- Python
- Google Gemini API
- FastAPI
- Pydantic
- asyncio
- JSON

## Run the FastAPI Application

```bash
py -m uvicorn main:app --reload
```

Open Swagger UI:

```text
http://127.0.0.1:8000/docs
```
