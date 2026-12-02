"""Start the existing application with the new studio; no app.py replacement."""
from openai_studio import router
from app import app
import uvicorn

app.include_router(router)

if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8000)
