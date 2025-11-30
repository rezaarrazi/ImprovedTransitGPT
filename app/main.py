"""FastAPI main application with Chainlit integration"""
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router
from chainlit.utils import mount_chainlit

app = FastAPI(title="Improved TransitGPT API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router, prefix="/api")

# Mount Chainlit app at /chainlit
mount_chainlit(app=app, target="app/chainlit_app.py", path="/chainlit")

@app.get("/")
async def root():
    """Root endpoint"""
    return {"message": "Improved TransitGPT API", "status": "running"}

@app.get("/health")
async def health():
    """Health check endpoint"""
    return {"status": "healthy"}

