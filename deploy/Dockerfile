# Audio Jev server for a Linux host. Build context = the folder deploy/stage.sh makes:
#   audio-decider/{server,cpp/src,web}  and  audio-decider-data/{step3c/models,raw/cmudict}
# The paths match the Mac layout, so server/Makefile's built-in model, dictionary and page paths work as is.
FROM debian:trixie-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ make libboost-dev curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*
# ONNX Runtime 1.32.0 release (same version as the Mac build), checked against GitHub's sha256.
ARG ORT_VERSION=1.32.0
RUN set -e; case "$(uname -m)" in \
      x86_64)  a=x64;     sum=bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503 ;; \
      aarch64) a=aarch64; sum=81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939 ;; \
      *) echo "no ONNX Runtime build for $(uname -m)"; exit 1 ;; esac; \
    f=onnxruntime-linux-$a-$ORT_VERSION.tgz; \
    curl -fsSLo /tmp/$f https://github.com/microsoft/onnxruntime/releases/download/v$ORT_VERSION/$f; \
    echo "$sum  /tmp/$f" | sha256sum -c -; \
    mkdir -p /opt/onnxruntime; tar xzf /tmp/$f -C /opt/onnxruntime --strip-components=1; rm /tmp/$f
COPY . /app
# Boost sits in /usr/include; passing that as -isystem breaks g++'s #include_next <stdlib.h>, so link it elsewhere.
RUN mkdir -p /opt/boost && ln -s /usr/include/boost /opt/boost/boost \
 && make -C /app/audio-decider/server ORT_DIR=/opt/onnxruntime BOOST_INCLUDE=/opt/boost build/server

FROM debian:trixie-slim
COPY --from=build /opt/onnxruntime/lib /opt/onnxruntime/lib
COPY --from=build /app/audio-decider/server/build/server /app/audio-decider/server/build/server
COPY --from=build /app/audio-decider/web /app/audio-decider/web
COPY --from=build /app/audio-decider-data /app/audio-decider-data
RUN useradd --system --no-create-home app
USER app
# Hosts set PORT. MAX_STREAMS = most people at once (about 11 ms CPU per person per 100 ms update).
ENV PORT=8080 MAX_STREAMS=8
EXPOSE 8080
CMD ["sh", "-c", "exec /app/audio-decider/server/build/server --host 0.0.0.0 --port \"$PORT\" --max-streams \"$MAX_STREAMS\""]
