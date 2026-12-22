FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[model]" && (pip uninstall -y torchao || true)
RUN git clone -q https://github.com/Tencent/EVIE.git /opt/EVIE \
    && git -C /opt/EVIE checkout -q 70b8a2be14de7285970a05ac0f670f768abad966
ENV EVIE_DIR=/opt/EVIE HF_HOME=/hf VDQA_MODEL_HOST=0.0.0.0
EXPOSE 8001
CMD ["vdqa-model"]
