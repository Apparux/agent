use std::collections::{HashMap, HashSet};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::time::Duration;

use futures_util::stream::{FuturesUnordered, StreamExt};
use tokio::net::UdpSocket;
use tokio::time::{timeout, Instant};

const DNS_PORT: u16 = 53;
const MAX_QUERIES: usize = 8;
const MAX_SERVERS: usize = 2;
const BATCH_TIMEOUT: Duration = Duration::from_millis(2_000);
const PER_SERVER_TIMEOUT: Duration = Duration::from_millis(1_200);

/// Best-effort concurrent PTR lookup for intermediate trace hops using the system
/// resolvers in `/etc/resolv.conf`. Returns lowercase hostnames without trailing dots.
pub(super) async fn lookup_many(ips: &[IpAddr]) -> HashMap<IpAddr, Vec<String>> {
    let servers = resolv_nameservers();
    if servers.is_empty() || ips.is_empty() {
        return HashMap::new();
    }
    lookup_many_with_servers(ips, &servers, BATCH_TIMEOUT).await
}

async fn lookup_many_with_servers(
    ips: &[IpAddr],
    servers: &[SocketAddr],
    budget: Duration,
) -> HashMap<IpAddr, Vec<String>> {
    let mut seen = HashSet::new();
    let unique: Vec<IpAddr> = ips.iter().copied().filter(|ip| seen.insert(*ip)).take(MAX_QUERIES).collect();
    if unique.is_empty() || servers.is_empty() {
        return HashMap::new();
    }
    let deadline = Instant::now() + budget;
    let mut tasks: FuturesUnordered<_> =
        unique.into_iter().map(|ip| async move { (ip, lookup_one(ip, servers, deadline).await) }).collect();
    let mut out = HashMap::new();
    while let Some((ip, names)) = tasks.next().await {
        if !names.is_empty() {
            out.insert(ip, names);
        }
    }
    out
}

async fn lookup_one(ip: IpAddr, servers: &[SocketAddr], deadline: Instant) -> Vec<String> {
    let txid = rand::random::<u16>();
    let Some(query) = build_ptr_query(txid, ip) else {
        return Vec::new();
    };
    for &server in servers.iter().take(MAX_SERVERS) {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let wait = deadline.saturating_duration_since(now).min(PER_SERVER_TIMEOUT);
        match timeout(wait, query_server(server, txid, &query)).await {
            Ok(Some(names)) => return names,
            Ok(None) | Err(_) => continue,
        }
    }
    Vec::new()
}

async fn query_server(server: SocketAddr, txid: u16, query: &[u8]) -> Option<Vec<String>> {
    let bind: SocketAddr = match server {
        SocketAddr::V4(_) => SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0),
        SocketAddr::V6(_) => SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 0),
    };
    let socket = UdpSocket::bind(bind).await.ok()?;
    socket.connect(server).await.ok()?;
    socket.send(query).await.ok()?;
    let mut buf = [0u8; 1024];
    let n = socket.recv(&mut buf).await.ok()?;
    parse_ptr_response(&buf[..n], txid)
}

fn resolv_nameservers() -> Vec<SocketAddr> {
    let Ok(content) = std::fs::read_to_string("/etc/resolv.conf") else {
        return Vec::new();
    };
    parse_resolv_conf(&content)
}

fn parse_resolv_conf(content: &str) -> Vec<SocketAddr> {
    let mut servers = Vec::new();
    for line in content.lines() {
        let line = line.split(['#', ';']).next().unwrap_or("").trim();
        let mut parts = line.split_whitespace();
        if parts.next() != Some("nameserver") {
            continue;
        }
        let Some(raw) = parts.next() else {
            continue;
        };
        let addr_str = raw.split('%').next().unwrap_or(raw);
        let Ok(ip) = addr_str.parse::<IpAddr>() else {
            continue;
        };
        let addr = SocketAddr::new(ip, DNS_PORT);
        if !servers.contains(&addr) {
            servers.push(addr);
            if servers.len() == MAX_SERVERS {
                break;
            }
        }
    }
    servers
}

fn reverse_name(ip: IpAddr) -> String {
    match ip {
        IpAddr::V4(v4) => {
            let [a, b, c, d] = v4.octets();
            format!("{d}.{c}.{b}.{a}.in-addr.arpa")
        }
        IpAddr::V6(v6) => {
            let mut out = String::with_capacity(72);
            for &byte in v6.octets().iter().rev() {
                let lo = byte & 0x0f;
                let hi = byte >> 4;
                let hex = |n: u8| char::from(if n < 10 { b'0' + n } else { b'a' + (n - 10) });
                out.push(hex(lo));
                out.push('.');
                out.push(hex(hi));
                out.push('.');
            }
            out.push_str("ip6.arpa");
            out
        }
    }
}

fn build_ptr_query(txid: u16, ip: IpAddr) -> Option<Vec<u8>> {
    let name = reverse_name(ip);
    let mut packet = Vec::with_capacity(12 + name.len() + 6);
    packet.extend_from_slice(&txid.to_be_bytes());
    packet.extend_from_slice(&0x0100u16.to_be_bytes()); // standard recursive query
    packet.extend_from_slice(&1u16.to_be_bytes()); // QDCOUNT = 1
    packet.extend_from_slice(&0u16.to_be_bytes()); // ANCOUNT
    packet.extend_from_slice(&0u16.to_be_bytes()); // NSCOUNT
    packet.extend_from_slice(&0u16.to_be_bytes()); // ARCOUNT
    for label in name.split('.') {
        let len = u8::try_from(label.len()).ok()?;
        if len == 0 || len > 63 {
            return None;
        }
        packet.push(len);
        packet.extend_from_slice(label.as_bytes());
    }
    packet.push(0); // root label
    packet.extend_from_slice(&12u16.to_be_bytes()); // QTYPE = PTR
    packet.extend_from_slice(&1u16.to_be_bytes()); // QCLASS = IN
    Some(packet)
}

fn parse_ptr_response(packet: &[u8], expected_txid: u16) -> Option<Vec<String>> {
    if packet.len() < 12 {
        return None;
    }
    let txid = u16::from_be_bytes([packet[0], packet[1]]);
    if txid != expected_txid {
        return None;
    }
    let flags = u16::from_be_bytes([packet[2], packet[3]]);
    let is_response = (flags & 0x8000) != 0;
    let rcode = flags & 0x000f;
    if !is_response {
        return None;
    }
    if rcode == 3 {
        // NXDOMAIN is a definitive answer: no need to retry the next resolver.
        return Some(Vec::new());
    }
    if rcode != 0 {
        return None;
    }
    let qdcount = u16::from_be_bytes([packet[4], packet[5]]) as usize;
    let ancount = u16::from_be_bytes([packet[6], packet[7]]) as usize;
    let mut pos = 12;
    for _ in 0..qdcount {
        pos = skip_name(packet, pos)?;
        pos = pos.checked_add(4)?;
        if pos > packet.len() {
            return None;
        }
    }
    let mut names = Vec::new();
    for _ in 0..ancount {
        pos = skip_name(packet, pos)?;
        if pos.checked_add(10)? > packet.len() {
            return None;
        }
        let rtype = u16::from_be_bytes([packet[pos], packet[pos + 1]]);
        let rclass = u16::from_be_bytes([packet[pos + 2], packet[pos + 3]]);
        let rdlength = u16::from_be_bytes([packet[pos + 8], packet[pos + 9]]) as usize;
        pos += 10;
        let rdata_end = pos.checked_add(rdlength)?;
        if rdata_end > packet.len() {
            return None;
        }
        if rtype == 12 && rclass == 1 {
            if let Some(name) = read_name(packet, pos) {
                if !name.is_empty() && !names.contains(&name) {
                    names.push(name);
                }
            }
        }
        pos = rdata_end;
    }
    Some(names)
}

fn skip_name(packet: &[u8], mut pos: usize) -> Option<usize> {
    let mut steps = 0;
    loop {
        if pos >= packet.len() || steps > 128 {
            return None;
        }
        steps += 1;
        let len = packet[pos];
        if len == 0 {
            return Some(pos + 1);
        }
        if (len & 0xc0) == 0xc0 {
            return (pos + 2 <= packet.len()).then_some(pos + 2);
        }
        if (len & 0xc0) != 0 {
            return None;
        }
        pos = pos.checked_add(1 + usize::from(len))?;
    }
}

fn read_name(packet: &[u8], start: usize) -> Option<String> {
    let mut pos = start;
    let mut out = String::new();
    let mut jumps = 0;
    let mut labels = 0;
    loop {
        if pos >= packet.len() || labels > 128 {
            return None;
        }
        let len = packet[pos];
        if len == 0 {
            return Some(out);
        }
        if (len & 0xc0) == 0xc0 {
            if pos + 1 >= packet.len() || jumps >= 16 {
                return None;
            }
            let ptr = usize::from(u16::from_be_bytes([len & 0x3f, packet[pos + 1]]));
            if ptr >= packet.len() {
                return None;
            }
            pos = ptr;
            jumps += 1;
            continue;
        }
        if (len & 0xc0) != 0 {
            return None;
        }
        let next = pos.checked_add(1 + usize::from(len))?;
        if next > packet.len() {
            return None;
        }
        let label = std::str::from_utf8(&packet[pos + 1..next]).ok()?;
        if !out.is_empty() {
            out.push('.');
        }
        if out.len() + label.len() > 255 {
            return None;
        }
        out.push_str(&label.to_ascii_lowercase());
        pos = next;
        labels += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_resolv_conf_and_reverse_names() {
        let conf = "# comment\nsearch local\nnameserver 127.0.0.53 # stub\nnameserver 2001:4860:4860::8888%eth0\nnameserver 1.1.1.1\n";
        let servers = parse_resolv_conf(conf);
        assert_eq!(
            servers,
            vec![
                "127.0.0.53:53".parse::<SocketAddr>().unwrap(),
                "[2001:4860:4860::8888]:53".parse::<SocketAddr>().unwrap(),
            ]
        );
        assert_eq!(reverse_name("203.22.178.94".parse().unwrap()), "94.178.22.203.in-addr.arpa");
        assert_eq!(
            reverse_name("2001:db8::1".parse().unwrap()),
            "1.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.8.b.d.0.1.0.0.2.ip6.arpa"
        );
    }

    fn encode_name(name: &str) -> Vec<u8> {
        let mut out = Vec::new();
        for label in name.split('.') {
            out.push(label.len() as u8);
            out.extend_from_slice(label.as_bytes());
        }
        out.push(0);
        out
    }

    #[tokio::test]
    async fn resolves_multiple_compressed_ptr_records_over_udp() {
        let server = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let addr = server.local_addr().unwrap();
        let responder = tokio::spawn(async move {
            let mut req = [0u8; 512];
            let (n, peer) = server.recv_from(&mut req).await.unwrap();
            let mut resp = Vec::new();
            resp.extend_from_slice(&req[0..2]); // txid
            resp.extend_from_slice(&0x8180u16.to_be_bytes()); // standard response, NOERROR
            resp.extend_from_slice(&1u16.to_be_bytes()); // QDCOUNT = 1
            resp.extend_from_slice(&2u16.to_be_bytes()); // ANCOUNT = 2
            resp.extend_from_slice(&0u16.to_be_bytes());
            resp.extend_from_slice(&0u16.to_be_bytes());
            resp.extend_from_slice(&req[12..n]); // echo question

            // Answer 1: full name "CTCN2.CN.CAN.CTGNet"
            let rdata1 = encode_name("CTCN2.CN.CAN.CTGNet");
            resp.extend_from_slice(&0xc00cu16.to_be_bytes()); // pointer to question name
            resp.extend_from_slice(&12u16.to_be_bytes()); // PTR
            resp.extend_from_slice(&1u16.to_be_bytes()); // IN
            resp.extend_from_slice(&60u32.to_be_bytes()); // TTL
            resp.extend_from_slice(&(rdata1.len() as u16).to_be_bytes());
            let rdata1_offset = resp.len();
            resp.extend_from_slice(&rdata1);

            // Answer 2: "CTCN2.CN.HKG" + pointer to "CTGNet" suffix inside Answer 1
            let suffix_offset = (rdata1_offset + 6 + 3 + 4) as u16;
            let mut rdata2 = Vec::new();
            for label in ["CTCN2", "CN", "HKG"] {
                rdata2.push(label.len() as u8);
                rdata2.extend_from_slice(label.as_bytes());
            }
            rdata2.extend_from_slice(&(0xc000u16 | suffix_offset).to_be_bytes());
            resp.extend_from_slice(&0xc00cu16.to_be_bytes());
            resp.extend_from_slice(&12u16.to_be_bytes());
            resp.extend_from_slice(&1u16.to_be_bytes());
            resp.extend_from_slice(&60u32.to_be_bytes());
            resp.extend_from_slice(&(rdata2.len() as u16).to_be_bytes());
            resp.extend_from_slice(&rdata2);

            server.send_to(&resp, peer).await.unwrap();
        });

        let ip: IpAddr = "203.22.178.94".parse().unwrap();
        let found = lookup_many_with_servers(&[ip], &[addr], Duration::from_secs(1)).await;
        responder.await.unwrap();
        assert_eq!(
            found.get(&ip).unwrap(),
            &vec!["ctcn2.cn.can.ctgnet".to_string(), "ctcn2.cn.hkg.ctgnet".to_string()]
        );
    }

    #[test]
    fn rejects_compression_pointer_loops() {
        let mut resp = vec![0x12, 0x34, 0x81, 0x80, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00];
        // Answer with name = root, type PTR, class IN, ttl 0, rdlen 2, rdata = pointer to self
        resp.extend_from_slice(&[0x00, 0x00, 0x0c, 0x00, 0x01, 0, 0, 0, 0, 0x00, 0x02]);
        let ptr = (resp.len() as u16) | 0xc000;
        resp.extend_from_slice(&ptr.to_be_bytes());
        assert_eq!(parse_ptr_response(&resp, 0x1234), Some(Vec::new()));
    }
}
