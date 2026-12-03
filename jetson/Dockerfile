# NormaCore Station for the Jetson (WendyOS, linux/arm64).
# The fetch stage runs on the build machine's own CPU, so an x86 laptop needs no emulation.
FROM --platform=$BUILDPLATFORM alpine:3.20 AS fetch
ARG STATION_VERSION=v0.1.0-beta.11
RUN apk add --no-cache curl \
 && curl -fsSL -o /tmp/station.tar.gz \
      "https://github.com/norma-core/norma-core/releases/download/${STATION_VERSION}/station-linux-arm64.tar.gz" \
 && mkdir -p /out \
 && tar -xzf /tmp/station.tar.gz -C /out \
 && chmod +x /out/station

FROM debian:bookworm-slim
COPY --from=fetch /out/station /usr/local/bin/station
# station.yaml and station_data/ live here; wendy.json mounts a persistent volume on it.
WORKDIR /data
EXPOSE 8888 8889
# Web UI on 8889, TCP API on 8888, both on all interfaces (host networking).
CMD ["station", "--web", "--tcp"]
