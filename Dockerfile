FROM node:22-slim AS frontend-build
WORKDIR /frontend
COPY web/frontend/package.json web/frontend/package-lock.json* ./
RUN npm ci
COPY web/frontend/ ./
RUN npm run build

FROM python:3.11-slim
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY sagax/ ./sagax/
COPY starter-kit/core/ ./starter-kit/core/
COPY web/ ./web/
COPY --from=frontend-build /static ./web/static

ENV PYTHONUNBUFFERED=1
ENV SAGAX_HOST=0.0.0.0
ENV PORT=8000
ENV SAGAX_WORKERS=2

EXPOSE 8000

CMD ["python", "web/app.py"]
