FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY train.py app.py operations.py index.html lab.html horizons.json benchmark.json ./
ENV OMP_NUM_THREADS=1
RUN python train.py
USER 10001
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8000"]
