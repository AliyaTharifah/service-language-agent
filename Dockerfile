# Gunakan base image Python 3.11 yang ringan
FROM python:3.11-slim

# Hindari file .pyc dan buffering output di log
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Direktori kerja di dalam container
WORKDIR /app

# Salin dan instal dependensi terlebih dahulu (manfaatkan layer cache Docker)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Salin seluruh kode aplikasi
COPY . .

# Hugging Face Spaces menggunakan port 7860
EXPOSE 7860

# Jalankan server
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
