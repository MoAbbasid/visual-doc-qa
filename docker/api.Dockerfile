FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[api,ui]"
ENV VDQA_API_HOST=0.0.0.0 VDQA_DATA_DIR=/data
EXPOSE 8000
CMD ["vdqa-api"]
