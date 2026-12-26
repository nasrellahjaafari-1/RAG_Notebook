# Start from a small official Python image
FROM python:3.11-slim
WORKDIR /app

# Install dependencies first (Docker caches this layer = faster rebuilds)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy our code
COPY . .

EXPOSE 8501
# 0.0.0.0 makes the site reachable from outside the container
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
