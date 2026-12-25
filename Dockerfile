# Build with the full Rust toolchain, then keep only the binary. No dependencies
# means no crates to fetch, which is why this image builds in seconds.
FROM rust:1-slim-bookworm AS build
WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release --bin whisperglow

FROM debian:bookworm-slim
RUN useradd --create-home --shell /usr/sbin/nologin whisperglow
COPY --from=build /app/target/release/whisperglow /usr/local/bin/whisperglow
USER whisperglow
ENV PORT=8080
EXPOSE 8080
CMD ["whisperglow"]
