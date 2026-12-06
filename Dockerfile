FROM python:3.12-slim
RUN apt-get update && apt-get install -y libgl1 libglib2.0-0 libegl1 libgles2
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python download_models.py
ENV PUBLIC=1
CMD gunicorn -w 1 --threads 4 -b 0.0.0.0:${PORT:-10000} app:app
