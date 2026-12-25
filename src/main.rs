//! The HTTP face of WhisperGlow. One thread per connection and no framework:
//! the work per request is a few milliseconds of arithmetic, so there is nothing
//! worth queueing behind.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::Duration;

use whisperglow::{analysis_json, analyze, error_json, health_json, Format, ENGINE, VERSION};

const MAX_HEADER: usize = 64 * 1024;
const MAX_BODY: usize = 64 * 1024 * 1024;

fn main() {
    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(8080);
    let addr = format!("0.0.0.0:{}", port);
    let listener = match TcpListener::bind(&addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("whisperglow: cannot bind {}: {}", addr, e);
            std::process::exit(1);
        }
    };
    println!("{} {} listening on {}", ENGINE, VERSION, addr);
    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                thread::spawn(move || {
                    let _ = serve(stream);
                });
            }
            Err(_) => continue,
        }
    }
}

struct Request {
    method: String,
    target: String,
    content_type: String,
    body: Vec<u8>,
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn header_value(head: &str, name: &str) -> String {
    for line in head.split("\r\n").skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case(name) {
                return v.trim().to_string();
            }
        }
    }
    String::new()
}

fn read_request(stream: &mut TcpStream) -> Result<Request, String> {
    let mut buf: Vec<u8> = Vec::with_capacity(8192);
    let mut chunk = [0u8; 8192];
    let split = loop {
        if let Some(p) = find(&buf, b"\r\n\r\n") {
            break p;
        }
        if buf.len() > MAX_HEADER {
            return Err("request header too large".into());
        }
        let n = stream.read(&mut chunk).map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("connection closed".into());
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..split]).to_string();
    let mut lines = head.split("\r\n");
    let first = lines.next().unwrap_or("");
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("/").to_string();

    /* curl and friends announce a body before sending it; answering the
       announcement is what keeps large uploads from stalling. */
    if header_value(&head, "expect").eq_ignore_ascii_case("100-continue") {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
    }

    let want: usize = header_value(&head, "content-length")
        .parse()
        .unwrap_or(0)
        .min(MAX_BODY);
    let mut body: Vec<u8> = Vec::with_capacity(want.min(1 << 20));
    let already = &buf[split + 4..];
    body.extend_from_slice(&already[..already.len().min(want)]);
    while body.len() < want {
        let n = stream.read(&mut chunk).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        let take = n.min(want - body.len());
        body.extend_from_slice(&chunk[..take]);
    }
    Ok(Request {
        method,
        target,
        content_type: header_value(&head, "content-type"),
        body,
    })
}

fn query(target: &str) -> (String, Vec<(String, String)>) {
    match target.split_once('?') {
        Some((path, q)) => {
            let pairs = q
                .split('&')
                .filter_map(|p| {
                    let (k, v) = p.split_once('=')?;
                    Some((k.to_string(), v.to_string()))
                })
                .collect();
            (path.to_string(), pairs)
        }
        None => (target.to_string(), Vec::new()),
    }
}

fn param(pairs: &[(String, String)], name: &str) -> Option<String> {
    pairs.iter().find(|(k, _)| k == name).map(|(_, v)| v.clone())
}

fn respond(stream: &mut TcpStream, status: &str, kind: &str, body: &str) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
        status,
        kind,
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn serve(mut stream: TcpStream) -> std::io::Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
    let request = match read_request(&mut stream) {
        Ok(r) => r,
        Err(e) => return respond(&mut stream, "400 Bad Request", "application/json", &error_json(&e)),
    };
    let (path, pairs) = query(&request.target);

    if path == "/health" || path == "/healthz" {
        return respond(&mut stream, "200 OK", "application/json", &health_json());
    }
    if path == "/" {
        let text = format!(
            "{engine} {version}\n\n\
             GET  /health                     liveness and version\n\
             POST /v1/detect                  measure voice in an audio body\n\
             \n\
             Query for /v1/detect:\n\
             format=wav|pcm16|f32             default is sniffed: WAV if it starts RIFF\n\
             rate=16000&channels=1            for raw pcm16 and f32\n\
             windows=1                        include per-frame probability\n",
            engine = ENGINE,
            version = VERSION
        );
        return respond(&mut stream, "200 OK", "text/plain; charset=utf-8", &text);
    }
    if path == "/v1/detect" {
        if request.method != "POST" {
            return respond(
                &mut stream,
                "405 Method Not Allowed",
                "application/json",
                &error_json("use POST with an audio body"),
            );
        }
        let format = match param(&pairs, "format") {
            Some(f) => match Format::parse(&f) {
                Some(f) => f,
                None => {
                    return respond(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        &error_json("unknown format; use wav, pcm16 or f32"),
                    )
                }
            },
            None => {
                let riff = request.body.len() > 4 && &request.body[0..4] == b"RIFF";
                let wav_type = request.content_type.to_ascii_lowercase().contains("wav");
                if riff || wav_type {
                    Format::Wav
                } else {
                    Format::Pcm16
                }
            }
        };
        let rate: u32 = param(&pairs, "rate").and_then(|r| r.parse().ok()).unwrap_or(16_000);
        let channels: u16 = param(&pairs, "channels").and_then(|c| c.parse().ok()).unwrap_or(1);
        let windows = param(&pairs, "windows").map(|w| w == "1" || w == "true").unwrap_or(false);
        match analyze(&request.body, format, rate, channels, windows) {
            Ok(a) => {
                let body = analysis_json(&a, windows);
                respond(&mut stream, "200 OK", "application/json", &body)
            }
            Err(e) => respond(&mut stream, "400 Bad Request", "application/json", &error_json(&e)),
        }
    } else {
        respond(
            &mut stream,
            "404 Not Found",
            "application/json",
            &error_json("no such path; GET / lists what there is"),
        )
    }
}
