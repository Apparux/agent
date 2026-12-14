use std::net::IpAddr;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Backbone {
    Cn2,
    ChinaNet,
    Ctg,
    Unicom9929,
    Unicom4837,
    Cmin2,
    Cmi,
}

// Backbone interface ranges, not a database of every customer prefix originated by these ASes.
// APNIC's CN2-BB allocation: https://rdap.apnic.net/ip/59.43.71.215 . IPv4/v6 announcements:
// https://bgp.he.net/AS4809#_prefixes6  https://bgp.he.net/AS23764#_prefixes
// https://bgp.he.net/AS9929#_prefixes   https://bgp.he.net/AS9929#_prefixes6
// https://bgp.he.net/AS58453#_prefixes  https://bgp.he.net/AS58807#_prefixes6
// CN2 grade heuristic: https://www.vmrack.net/zh-CN/articles/vps/how-to-detect-cn2-gia-line
// CTG transit: https://www.nodeloc.com/t/topic/48271 . CTG more-specifics: https://radar.cloudflare.com/routing/as23764
// AS4134 IPv6 transit interfaces: https://www.nodeloc.com/t/topic/78869
// Fujian AS4837 transit: https://blog.iks.moe/posts/google-cloud-asia-east1-network-2026/#9
fn backbone(ip: IpAddr) -> Option<Backbone> {
    use Backbone::*;
    match ip {
        IpAddr::V4(v4) => match v4.octets() {
            [59, 43, ..] => Some(Cn2),
            // 202.97.128/17 belongs to the Unicom Shanxi, Liaoning and Heilongjiang provincial networks.
            // https://bgp.he.net/net/202.97.128.0/19 and https://bgp.he.net/net/202.97.192.0/18
            [202, 97, 0..=127, _] => Some(ChinaNet),
            [69, 194, 163 | 165 | 166 | 171..=173 | 175, _] | [203, 12, 200..=205, _] | [203, 33, 10, _] => {
                Some(Ctg)
            }
            // 210.78.0/19 (unannounced UNICOM-CN) and 210.14.192/18 (AS9929) are CUII transit ranges;
            // the remaining blocks in 210.78/16 and 210.14/16 include non-Unicom networks.
            // https://rdap.apnic.net/ip/210.78.28.161  https://rdap.apnic.net/ip/210.14.192.1
            // https://stat.ripe.net/data/announced-prefixes/data.json?resource=AS9929
            [218, 105, ..] | [210, 51, ..] | [210, 78, 0..=31, _] | [210, 14, 192..=255, _] => {
                Some(Unicom9929)
            }
            [219, 158, ..] => Some(Unicom4837),
            // Match specific CMIN2 interfaces before the broader CMI-INT-AS-AP and CMI-INT-HK allocations.
            // https://rdap.apnic.net/ip/223.118.0.0  https://rdap.apnic.net/ip/223.121.0.0
            [223, 120, 128..=255, _] | [223, 118, 32, _] | [223, 119, 8..=15 | 26..=31, _] => Some(Cmin2),
            [223, 118..=120, ..] | [223, 121, 0..=127, _] => Some(Cmi),
            _ => None,
        },
        IpAddr::V6(v6) => match v6.segments() {
            [0x240e, 0, 0xa, ..] => Some(ChinaNet),
            [0x240e, 0xeb, 0xe800..=0xf7ff, ..]
            | [0x240e, 0xf6, 0x8002 | 0x8003, ..]
            | [0x240e, 0xff, 0xc020 | 0xc02e, ..] => Some(Cn2),
            [0x2400, 0x9380, 0xa028, ..] | [0x240e, 0x97d, 0x8000, ..] => Some(Ctg),
            [0x2408, 0x8120, 1 | 2 | 0x7000..=0x7fff, ..] => Some(Unicom9929),
            [0x2408, 0x8000, 2 | 0xda01, ..] => Some(Unicom4837),
            [0x2402, 0x4f00, 0xf000..=0xffff, ..] => Some(Cmin2),
            [0x2402, 0x4f00, ..] => Some(Cmi),
            _ => None,
        },
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Evidence {
    Unknown,
    Access,
    Backbone,
}

/// The destination's access network says nothing about which international transit carried a packet.
/// A missing TTL can hide a 163 handoff even in an otherwise convincing sequence of CN2 routers.
pub(super) fn classify(
    hops: &[Option<IpAddr>],
    destination: IpAddr,
    reached: bool,
) -> (&'static str, bool, Evidence) {
    use Backbone::*;
    let mut observed = Vec::new();
    let mut access = None;
    let mut cn2_interfaces = std::collections::HashSet::new();
    for &ip in hops.iter().flatten().filter(|ip| **ip != destination) {
        if let Some(net) = backbone(ip) {
            // CTGI-HK allocations with only a historical AS23764 announcement are weaker evidence.
            // https://rdap.apnic.net/ip/69.194.166.1
            // https://stat.ripe.net/data/routing-history/data.json?resource=69.194.165.0/24
            if matches!(ip, IpAddr::V4(v4) if matches!(v4.octets(), [69, 194, 165 | 166, _])) {
                access.get_or_insert("CTG");
                continue;
            }
            if net == Cn2 {
                cn2_interfaces.insert(ip);
            }
            if !observed.contains(&net) {
                observed.push(net);
            }
            continue;
        }
        // Use operator allocations only when there is no identifiable backbone interface.
        access = access.or(match ip {
            IpAddr::V4(v4) => match v4.octets() {
                [202, 97, 128..=255, _] => Some("4837"),
                // Domestic CMNET backbone: https://rdap.apnic.net/ip/221.176.0.0
                [221, 176..=183, ..] => Some("CMI"),
                _ => None,
            },
            IpAddr::V6(v6) => match v6.segments() {
                [0x240e, 0x0000..=0x3fff, ..] => Some("163"),
                [0x2408, 0x8000..=0x8fff, ..] => Some("4837"),
                [0x2409, 0x8000..=0x8fff, ..] => Some("CMI"),
                _ => None,
            },
        });
    }
    // Ordinary domestic handoffs can follow premium transit. Where premium networks themselves
    // disagree, report the first one traversed and flag the ambiguous path.
    let mut transit = observed.iter().filter(|net| !matches!(net, ChinaNet | Unicom4837 | Cmi));
    let premium = transit.next();
    let conflict = transit.next().is_some() || (premium.is_none() && observed.len() > 1);
    let incomplete = conflict || !reached || hops.contains(&None);
    let label = match premium.or(observed.first()) {
        Some(Cn2) if observed.contains(&ChinaNet) => "CN2 GT",
        Some(Cn2) => return ("CN2 GIA", incomplete || cn2_interfaces.len() < 2, Evidence::Backbone),
        Some(ChinaNet) => "163",
        Some(Ctg) => "CTG",
        Some(Unicom9929) => "9929",
        Some(Unicom4837) => "4837",
        Some(Cmin2) => "CMIN2",
        Some(Cmi) => "CMI",
        None => {
            return access
                .map_or(("unknown", false, Evidence::Unknown), |label| (label, true, Evidence::Access))
        }
    };
    (label, incomplete, Evidence::Backbone)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn san_jose_to_fujian_mobile() {
        let destination = "211.138.151.161".parse().unwrap();
        let hops = [
            None,
            Some("4.68.127.18".parse().unwrap()),
            Some("223.118.18.158".parse().unwrap()),
            Some("221.183.92.205".parse().unwrap()),
            Some(destination),
        ];
        let (label, inferred, _) = classify(&hops, destination, true);
        assert_eq!((label, inferred), ("CMI", true));
    }

    #[test]
    fn frankfurt_to_fujian_unicom_9929() {
        let destination = "36.248.48.211".parse().unwrap();
        let hops = [
            None,
            None,
            None,
            Some("162.255.48.205".parse().unwrap()),
            Some("210.78.28.161".parse().unwrap()),
            Some("210.78.30.166".parse().unwrap()),
            Some("219.158.32.45".parse().unwrap()),
            None,
            Some("219.158.18.238".parse().unwrap()),
            Some("58.22.97.246".parse().unwrap()),
            Some("58.22.97.78".parse().unwrap()),
        ];
        let (label, inferred, _) = classify(&hops, destination, false);
        assert_eq!((label, inferred), ("9929", true));
    }

    #[test]
    fn backbone_handoffs_holes_and_access_only_evidence() {
        let dest = "2408:8888::8".parse().unwrap();
        for (trace, reached, expected) in [
            ("59.43.1.2", true, ("CN2 GIA", true)),
            ("59.43.1.2 59.43.2.3", true, ("CN2 GIA", false)),
            ("59.43.1.2 * 59.43.2.3", true, ("CN2 GIA", true)),
            ("59.43.1.2 59.43.2.3", false, ("CN2 GIA", true)),
            ("59.43.1.2 59.43.2.3 210.51.1.1", true, ("CN2 GIA", true)),
            ("* 202.97.2.1 59.43.1.2", false, ("CN2 GT", true)),
            ("202.97.2.1 59.43.1.2 210.51.1.1", true, ("CN2 GT", true)),
            ("210.51.1.1 202.97.2.1 59.43.1.2", true, ("9929", true)),
            ("219.158.1.2 202.97.2.1", true, ("4837", true)),
            ("202.97.138.10 59.43.1.2", true, ("CN2 GIA", true)),
            ("202.97.192.10", true, ("4837", true)),
            ("* 202.97.1.1", false, ("163", true)),
            ("* 69.194.172.1", false, ("CTG", true)),
            ("69.194.165.1", true, ("CTG", true)),
            ("* 218.105.1.1 210.51.1.1 219.158.1.1", false, ("9929", true)),
            ("218.105.1.1 223.120.128.0", true, ("9929", true)),
            ("210.78.0.1", true, ("9929", false)),
            ("210.78.31.255", true, ("9929", false)),
            ("210.78.32.0", true, ("unknown", false)),
            ("210.78.134.1", true, ("unknown", false)),
            ("210.78.160.1", true, ("unknown", false)),
            ("210.14.191.255", true, ("unknown", false)),
            ("210.14.192.1", true, ("9929", false)),
            ("210.14.255.254", true, ("9929", false)),
            ("* 219.158.1.2", false, ("4837", true)),
            ("* 223.118.18.158", false, ("CMI", true)),
            ("221.183.92.205", true, ("CMI", true)),
            ("223.118.32.1", true, ("CMIN2", false)),
            ("223.120.127.255", true, ("CMI", false)),
            ("* 223.120.0.1 223.120.128.0", false, ("CMIN2", true)),
            ("223.119.26.1", true, ("CMIN2", false)),
            ("223.119.29.255", true, ("CMIN2", false)),
            ("223.119.30.0", true, ("CMIN2", false)),
            ("223.119.31.255", true, ("CMIN2", false)),
            ("223.119.32.0", true, ("CMI", false)),
            ("223.121.127.255", true, ("CMI", false)),
            ("223.121.128.0", true, ("unknown", false)),
            ("2402:4f00:f000::1", true, ("CMIN2", false)),
            ("2402:4f00:2000::1", true, ("CMI", false)),
            ("2408:8120:1::1", true, ("9929", false)),
            ("240e:eb:e801::1", true, ("CN2 GIA", true)),
            ("240e:0:a::1 240e:eb:e801::1", true, ("CN2 GT", false)),
            ("2400:9380:a028::1", true, ("CTG", false)),
            ("240e:14::1", true, ("163", true)),
            ("2408:8200::1", true, ("4837", true)),
            ("2409:8034::1", true, ("CMI", true)),
            ("2408:8888::8", true, ("unknown", false)),
            ("10.1.1.1 * 59.44.0.1", false, ("unknown", false)),
            ("* * *", false, ("unknown", false)),
        ] {
            let hops: Vec<_> =
                trace.split_whitespace().map(|ip| (ip != "*").then(|| ip.parse().unwrap())).collect();
            let (label, inferred, _) = classify(&hops, dest, reached);
            assert_eq!((label, inferred), expected, "{trace}");
        }
    }
}
