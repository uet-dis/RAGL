# ragl-serving — poc-transformers-runtime with its dependencies baked in.
#
# The poc runtime pip-installs transformers/fastapi/uvicorn at every container start, so the
# install time lands inside the measured runtime-init window (w_i). Same base digest and same
# pinned versions as that runtime; only the install moves from startup to build time.
# app.py is still mounted from the model-server-app ConfigMap, as in the poc.
FROM pytorch/pytorch:2.14.0-cuda12.6-cudnn9-runtime@sha256:a77983eb7a3042ccf41a94da547a7f54a47fb70da15c36d67a8e8a329ebaa098

RUN pip install --no-cache-dir --break-system-packages \
    transformers==4.57.3 \
    fastapi==0.141.1 \
    "uvicorn[standard]==0.52.4"

WORKDIR /app
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
