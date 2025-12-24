# 1. Base OS
FROM ubuntu:24.04

# 2. Prevent interactive prompts
ENV DEBIAN_FRONTEND=noninteractive

# 3. System dependencies
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-venv \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 4. Set working directory
WORKDIR /app

# 5. Copy project files
COPY . .

# 6. Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt --break-system-packages

# 7. Flask environment variables
ENV FLASK_APP=app.py
ENV FLASK_RUN_HOST=0.0.0.0
ENV FLASK_RUN_PORT=5000

# 8. Expose port
EXPOSE 5000

# 9. Run Flask
CMD ["flask", "run"]
