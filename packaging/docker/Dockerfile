# Standalone MicroTriad image. Build from the repository root:
#   docker build -f packaging/docker/Dockerfile -t microtriad .
# Run on a project folder:
#   docker run --rm -v "$PWD:/work" microtriad run config.yaml
FROM python:3.13-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip wheel --no-cache-dir --no-deps . -w /dist

FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
COPY --from=build /dist /dist
COPY requirements.lock /tmp/requirements.lock
RUN grep -v -i "^colorama==" /tmp/requirements.lock > /tmp/constraints.txt \
    && pip install --no-cache-dir -c /tmp/constraints.txt "$(ls /dist/*.whl)[biom]" \
    && rm -rf /dist /tmp/*.txt /tmp/requirements.lock \
    && useradd --create-home --uid 1000 microtriad
USER microtriad
WORKDIR /work
ENTRYPOINT ["microtriad"]
CMD ["--help"]
