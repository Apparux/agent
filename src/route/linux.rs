use std::io;
use std::mem::{size_of, size_of_val, zeroed};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, UdpSocket};
use std::os::fd::{AsRawFd, RawFd};
use std::ptr;
use std::time::Duration;

use futures_util::stream::{FuturesUnordered, StreamExt};
use socket2::{Domain, Protocol, Socket, Type};
use tokio::io::Interest;
use tokio::time::{timeout_at, Instant};

use super::Trace;

const MAX_HOPS: u8 = 30;
const WAVE_SIZE: u8 = 6;
const RETRY_MAX_TTL: u8 = 19;
const HOP_WAIT: Duration = Duration::from_millis(450);
const ROUND_LIMIT: Duration = Duration::from_secs(28);

enum Reply {
    Hop(IpAddr),
    Reached,
    Unreachable(IpAddr),
}

/// Linux ip(7), ipv6(7) and recvmsg(2): MSG_ERRQUEUE returns sock_extended_err followed by
/// the *offender* address. msg_name instead describes the original destination at every TTL.
fn reply(fd: RawFd, destination: IpAddr, echo: bool) -> io::Result<Reply> {
    let mut packet = [0u8; 64];
    let mut iov = libc::iovec { iov_base: packet.as_mut_ptr().cast(), iov_len: packet.len() };
    // usize alignment satisfies cmsghdr on each Linux ABI we ship.
    let mut control = [0usize; 32];
    // SAFETY: zero means no optional pointers; the two installed buffers live through recvmsg.
    let mut msg: libc::msghdr = unsafe { zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = control.as_mut_ptr().cast();
    msg.msg_controllen = size_of_val(&control) as _;
    // SAFETY: msg, iov and the aligned ancillary buffer above are writable.
    let received = unsafe { libc::recvmsg(fd, &mut msg, libc::MSG_ERRQUEUE | libc::MSG_DONTWAIT) };
    if received < 0 {
        let e = io::Error::last_os_error();
        if e.kind() != io::ErrorKind::WouldBlock {
            return Err(e);
        }
        // SAFETY: the connected socket is still owned by hop and packet is writable for its length.
        let n = unsafe { libc::recv(fd, packet.as_mut_ptr().cast(), packet.len(), libc::MSG_DONTWAIT) };
        if n < 0 {
            return Err(io::Error::last_os_error());
        }
        if !echo || (n >= 8 && packet[0] == if destination.is_ipv4() { 0 } else { 129 }) {
            return Ok(Reply::Reached);
        }
        return Err(io::ErrorKind::WouldBlock.into());
    }
    // SAFETY: CMSG_* traverses kernel-written headers in the aligned buffer. Both payload types
    // are read only after checking cmsg_len, and unaligned reads also work on 32-bit targets.
    unsafe {
        let mut header = libc::CMSG_FIRSTHDR(&msg);
        while !header.is_null() {
            let v4 = destination.is_ipv4();
            let (level, kind) = recv_errors(destination);
            let address_len =
                if v4 { size_of::<libc::sockaddr_in>() } else { size_of::<libc::sockaddr_in6>() };
            let min = libc::CMSG_LEN((size_of::<libc::sock_extended_err>() + address_len) as u32);
            if (*header).cmsg_level == level && (*header).cmsg_type == kind && (*header).cmsg_len >= min as _
            {
                let data = libc::CMSG_DATA(header);
                let detail = ptr::read_unaligned(data.cast::<libc::sock_extended_err>());
                let addr = data.add(size_of::<libc::sock_extended_err>());
                let family = ptr::read_unaligned(addr.cast::<libc::sa_family_t>());
                let from = match (detail.ee_origin, i32::from(family)) {
                    (2, libc::AF_INET) => {
                        let addr = ptr::read_unaligned(addr.cast::<libc::sockaddr_in>());
                        IpAddr::V4(Ipv4Addr::from(addr.sin_addr.s_addr.to_ne_bytes()))
                    }
                    (3, libc::AF_INET6) => {
                        let addr = ptr::read_unaligned(addr.cast::<libc::sockaddr_in6>());
                        IpAddr::V6(Ipv6Addr::from(addr.sin6_addr.s6_addr))
                    }
                    _ => return Err(io::Error::from_raw_os_error(detail.ee_errno as i32)),
                };
                // RFC 792 / RFC 4443: only the destination's closed UDP port confirms delivery.
                // An administrator-prohibited reply from that same address still warrants trying echo.
                return Ok(match (v4, detail.ee_type, detail.ee_code) {
                    (true, 11, 0) | (false, 3, 0) => Reply::Hop(from),
                    (true, 3, 3) | (false, 1, 4) if !echo && from == destination => Reply::Reached,
                    _ => Reply::Unreachable(from),
                });
            }
            header = libc::CMSG_NXTHDR(&msg, header);
        }
    }
    Err(io::ErrorKind::InvalidData.into())
}

fn recv_errors(ip: IpAddr) -> (i32, i32) {
    match ip {
        IpAddr::V4(_) => (libc::IPPROTO_IP, libc::IP_RECVERR),
        IpAddr::V6(_) => (libc::IPPROTO_IPV6, libc::IPV6_RECVERR),
    }
}

/// A distinct connected socket per TTL keeps a late ICMP error from being assigned to the next
/// hop. Both UDP and Linux ping sockets are SOCK_DGRAM and require no CAP_NET_RAW.
async fn hop(ip: IpAddr, ttl: u8, echo: bool) -> io::Result<Reply> {
    let (domain, icmp, request) = match ip {
        IpAddr::V4(_) => (Domain::IPV4, Protocol::ICMPV4, 8),
        IpAddr::V6(_) => (Domain::IPV6, Protocol::ICMPV6, 128),
    };
    let socket = Socket::new(domain, Type::DGRAM, Some(if echo { icmp } else { Protocol::UDP }))?;
    socket.set_nonblocking(true)?;
    match ip {
        IpAddr::V4(_) => socket.set_ttl_v4(ttl.into())?,
        IpAddr::V6(_) => socket.set_unicast_hops_v6(ttl.into())?,
    }
    let (level, opt) = recv_errors(ip);
    let on: libc::c_int = 1;
    // SAFETY: setsockopt reads one c_int for either RECVERR option on an owned socket.
    let set = unsafe {
        libc::setsockopt(
            socket.as_raw_fd(),
            level,
            opt,
            std::ptr::from_ref(&on).cast(),
            size_of_val(&on) as _,
        )
    };
    if set < 0 {
        return Err(io::Error::last_os_error());
    }
    socket.connect(&SocketAddr::new(ip, if echo { 0 } else { 33434 }).into())?;
    let socket = tokio::net::UdpSocket::from_std(UdpSocket::from(socket))?;
    let payload = [if echo { request } else { 0 }, 0, 0, 0, 0, 0, 0, ttl];
    socket.send(&payload).await?;
    loop {
        let ready = socket.ready(Interest::READABLE | Interest::ERROR).await?;
        let interest = if ready.is_error() { Interest::ERROR } else { Interest::READABLE };
        match socket.try_io(interest, || reply(socket.as_raw_fd(), ip, echo)) {
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => continue,
            result => return result,
        }
    }
}

enum HopOutcome {
    Hop(IpAddr),
    Reached,
    Unreachable(IpAddr),
    Error(&'static str),
    Timeout,
}

async fn probe_ttl(ip: IpAddr, ttl: u8, echo: bool, deadline: Instant) -> HopOutcome {
    let now = Instant::now();
    if now >= deadline {
        return HopOutcome::Timeout;
    }
    match timeout_at(deadline.min(now + HOP_WAIT), hop(ip, ttl, echo)).await {
        Ok(Ok(Reply::Hop(from))) => HopOutcome::Hop(from),
        Ok(Ok(Reply::Reached)) => HopOutcome::Reached,
        Ok(Ok(Reply::Unreachable(from))) => HopOutcome::Unreachable(from),
        Ok(Err(e)) => HopOutcome::Error(match e.raw_os_error() {
            Some(libc::EAFNOSUPPORT) if ip.is_ipv6() && ttl == 1 => "no_ipv6",
            Some(libc::ENETUNREACH | libc::EHOSTUNREACH | libc::EADDRNOTAVAIL) => "unreachable",
            Some(libc::EACCES | libc::EPERM) => "permission_denied",
            _ => "probe_unavailable",
        }),
        Err(_) => HopOutcome::Timeout,
    }
}

async fn walk(ip: IpAddr, echo: bool, deadline: Instant) -> Trace {
    let mut trace = Trace::default();
    // Probe TTL 1 alone first so immediate local errors (`no_ipv6`, `permission_denied`,
    // `unreachable`) and single-hop targets return without opening extra sockets.
    match probe_ttl(ip, 1, echo, deadline).await {
        HopOutcome::Hop(from) => trace.hops.push(Some(from)),
        HopOutcome::Reached => {
            trace.hops.push(Some(ip));
            trace.reached = true;
            return trace;
        }
        HopOutcome::Unreachable(from) => {
            trace.hops.push(Some(from));
            trace.error = Some("unreachable");
            return trace;
        }
        HopOutcome::Error(code) => {
            trace.error = Some(code);
            return trace;
        }
        HopOutcome::Timeout => trace.hops.push(None),
    }

    let mut start = 2u8;
    while start <= MAX_HOPS {
        if Instant::now() >= deadline {
            break;
        }
        let end = start.saturating_add(WAVE_SIZE - 1).min(MAX_HOPS);
        let len = usize::from(end - start + 1);
        let mut outcomes: Vec<HopOutcome> = (0..len).map(|_| HopOutcome::Timeout).collect();
        {
            let mut batch: FuturesUnordered<_> = (start..=end)
                .map(|ttl| async move { (ttl, probe_ttl(ip, ttl, echo, deadline).await) })
                .collect();
            while let Some((ttl, outcome)) = batch.next().await {
                outcomes[usize::from(ttl - start)] = outcome;
            }
        }

        let stop_idx = outcomes
            .iter()
            .position(|o| {
                matches!(o, HopOutcome::Reached | HopOutcome::Unreachable(_) | HopOutcome::Error(_))
            })
            .unwrap_or(len);
        let has_signal = trace.hops.iter().any(Option::is_some)
            || outcomes[..stop_idx].iter().any(|o| matches!(o, HopOutcome::Hop(_)));
        let should_retry = Instant::now() < deadline
            && (stop_idx < len || (start <= RETRY_MAX_TTL && (has_signal || start == 2)));
        if should_retry {
            let silent: Vec<u8> = outcomes[..stop_idx]
                .iter()
                .enumerate()
                .filter_map(|(i, o)| matches!(o, HopOutcome::Timeout).then_some(start + i as u8))
                .collect();
            if !silent.is_empty() {
                let mut retries: FuturesUnordered<_> = silent
                    .into_iter()
                    .map(|ttl| async move { (ttl, probe_ttl(ip, ttl, echo, deadline).await) })
                    .collect();
                while let Some((ttl, outcome)) = retries.next().await {
                    if !matches!(outcome, HopOutcome::Timeout) {
                        outcomes[usize::from(ttl - start)] = outcome;
                    }
                }
            }
        }

        for outcome in outcomes {
            match outcome {
                HopOutcome::Hop(from) => trace.hops.push(Some(from)),
                HopOutcome::Timeout => trace.hops.push(None),
                HopOutcome::Reached => {
                    trace.hops.push(Some(ip));
                    trace.reached = true;
                    return trace;
                }
                HopOutcome::Unreachable(from) => {
                    trace.hops.push(Some(from));
                    trace.error = Some("unreachable");
                    return trace;
                }
                HopOutcome::Error(code) => {
                    trace.error = Some(code);
                    return trace;
                }
            }
        }
        start = end.saturating_add(1);
    }
    trace.error = Some("timeout");
    trace
}

fn stronger(left: (IpAddr, Trace), right: (IpAddr, Trace)) -> (IpAddr, Trace) {
    let rank = |(ip, path): &(IpAddr, Trace)| {
        let (label, _, evidence) = super::classify::classify(&path.hops, *ip, path.reached);
        ((evidence, path.reached, path.hops.iter().flatten().count()), label)
    };
    let (a, first) = rank(&left);
    let (b, second) = rank(&right);
    let conflict = left.1.conflict
        || right.1.conflict
        || (first != second
            && first != "unknown"
            && second != "unknown"
            && !super::classify::compatible_labels(first, second));
    let (ip, mut path) = if b > a { right } else { left };
    path.conflict = conflict;
    (ip, path)
}

pub(super) async fn trace(candidates: &[IpAddr]) -> (IpAddr, Trace) {
    let deadline = Instant::now() + ROUND_LIMIT;
    let mut best = None;
    for (i, &ip) in candidates.iter().enumerate() {
        let now = Instant::now();
        let budget = deadline.saturating_duration_since(now) / (candidates.len() - i) as u32;
        let udp = walk(ip, false, now + budget / 2).await;
        if udp.error == Some("no_ipv6") {
            return (ip, udp);
        }
        let attempt = match udp.reached || (udp.hops.is_empty() && udp.error == Some("unreachable")) {
            true => (ip, udp),
            false => stronger((ip, udp), (ip, walk(ip, true, now + budget).await)),
        };
        let reached = attempt.1.reached;
        best = Some(match best {
            Some(previous) => stronger(previous, attempt),
            None => attempt,
        });
        if reached || Instant::now() >= deadline {
            break;
        }
    }
    best.expect("probe supplies at least one same-family address")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn access_only_echo_cannot_replace_a_backbone() {
        let ip = IpAddr::V4(Ipv4Addr::LOCALHOST);
        let backbone = "223.120.128.1".parse().unwrap();
        let udp = Trace { hops: vec![Some(backbone)], ..Trace::default() };
        let echo = Trace {
            hops: vec![Some("221.183.92.205".parse().unwrap()), Some(ip)],
            reached: true,
            ..Trace::default()
        };
        let (_, chosen) = stronger((ip, udp), (ip, echo));
        assert_eq!(chosen.hops, [Some(backbone)]);
        assert!(chosen.conflict);
    }

    #[tokio::test]
    async fn an_unroutable_first_address_does_not_hide_loopback() {
        if UdpSocket::bind((Ipv6Addr::LOCALHOST, 0)).is_err() {
            return;
        }
        let ip = IpAddr::V6(Ipv6Addr::LOCALHOST);
        let (chosen, path) = trace(&["fe80::1".parse().unwrap(), ip]).await;
        assert!(path.reached);
        assert_eq!(chosen, ip);
    }

    #[tokio::test]
    async fn silent_hops_release_their_sockets_on_timeout_and_cancellation() {
        let ip = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2));
        let sink = tokio::net::UdpSocket::bind((ip, 33434)).await.unwrap();
        let path = walk(ip, false, Instant::now() + Duration::from_millis(30)).await;
        assert_eq!(path.error, Some("timeout"));
        assert_eq!(path.hops, [None]);
        let mut packet = [0; 8];
        let (_, source) = sink.recv_from(&mut packet).await.unwrap();
        UdpSocket::bind(source).unwrap();
        for _ in 0..32 {
            let (_, source) = tokio::select! {
                _ = hop(ip, 1, false) => panic!("the sink did not reply"),
                received = sink.recv_from(&mut packet) => received.unwrap(),
            };
            UdpSocket::bind(source).unwrap();
        }
    }

    #[tokio::test]
    async fn loopback_echo_reaches_the_target_or_reports_missing_permission() {
        for ip in [IpAddr::V4(Ipv4Addr::LOCALHOST), IpAddr::V6(Ipv6Addr::LOCALHOST)] {
            if ip.is_ipv6() && UdpSocket::bind((ip, 0)).is_err() {
                continue;
            }
            let path = walk(ip, true, Instant::now() + Duration::from_secs(2)).await;
            if path.error == Some("permission_denied") {
                assert!(path.hops.is_empty());
                continue;
            }
            assert!(path.reached, "{ip}: {:?}", path.error);
            assert_eq!(path.hops, [Some(ip)]);
        }
    }

    #[tokio::test]
    async fn closed_loopback_udp_ports_return_the_offender_in_one_hop() {
        for ip in [IpAddr::V4(Ipv4Addr::LOCALHOST), IpAddr::V6(Ipv6Addr::LOCALHOST)] {
            if ip.is_ipv6() && UdpSocket::bind((ip, 0)).is_err() {
                continue;
            }
            let path = walk(ip, false, Instant::now() + Duration::from_secs(2)).await;
            assert!(path.reached, "{ip}: {:?}", path.error);
            assert_eq!(path.hops, [Some(ip)]);
        }
    }
}
