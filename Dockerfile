# Use an official Python runtime with slim image
FROM python:3.10-slim

# Install system dependencies required by OpenCV
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory
WORKDIR /app

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application
COPY . .

# Set working directory to tracker_app to run the server
WORKDIR /app/tracker_app

# Expose the FastAPI port
EXPOSE 8000

# Command to run the FastAPI server
CMD ["python", "main.py"]
