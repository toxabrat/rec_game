FROM python:3.12-slim AS api
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && mkdir var && chown 10001:10001 var
COPY --chown=10001:10001 backend backend/
COPY --chown=10001:10001 data data/
COPY --chown=10001:10001 server.py .
COPY --chown=10001:10001 reports/measurements/catalog.json reports/measurements/catalog.json
COPY --chown=10001:10001 web/assets/inter.ttf web/assets/inter.ttf
USER 10001:10001
EXPOSE 8771
ENTRYPOINT ["python", "server.py", "--host", "0.0.0.0", "--port", "8771", "--metrics"]
CMD ["--steam", "--ranker", "bandit_plus", "--beta", "0"]

FROM nginx:stable-alpine AS web
COPY deploy/nginx.conf /etc/nginx/conf.d/default.conf
COPY web/ /srv/
RUN chmod -R a+rX /srv
EXPOSE 8080
