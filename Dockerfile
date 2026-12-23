FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8501

WORKDIR /app

# System runtime libs required by OR-Tools / matplotlib
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY .streamlit/ .streamlit/
COPY app/ app/
COPY src/ src/
COPY data/processed/ data/processed/
COPY docs/company/football_expert/tactical_config.json docs/company/football_expert/tactical_config.json
COPY reports/tables/ reports/tables/
COPY reports/figures/ reports/figures/
COPY reports/bilimsel_makale.md reports/bilimsel_makale.md
COPY reports/bilimsel_makale.docx reports/bilimsel_makale.docx

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health')" || exit 1

CMD ["sh", "-c", "streamlit run app/main.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true"]
