FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-eda.txt ./
RUN python -m pip install --upgrade pip && pip install -r requirements-eda.txt

COPY . .
RUN pip install .

EXPOSE 5151

CMD ["anpr-eda", "--dataset", "all", "--data-root", "/data"]
