# suretick in a container: docker build -t suretick . && docker run --rm -p 127.0.0.1:8000:8000 suretick
FROM python:3.12-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir . && useradd --create-home suretick
USER suretick

EXPOSE 8000
# Inside the container the server must listen on all interfaces; publish the port to
# 127.0.0.1 on the host (as above) to keep it private to your computer.
CMD ["suretick", "serve", "--host", "0.0.0.0", "--no-browser"]
