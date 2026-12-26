use std::collections::{HashMap, HashSet};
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
            // China Telecom Global (AS23764 / CTGI-HK / CTG-NETWORK / CTHKI-HK / CTE-NET):
            // - 69.194.160.0/20 & 63.140.0.0/20: CTGI-HK (ARIN/APNIC RDAP)
            // - 203.144.97.0/24..=203.144.106.0/24: CTG-NETWORK HK/SG (APNIC RDAP; .96 and .107..=127 are CHINANET-GD)
            // - 203.22.176.0/21: CTHKI-HK CN2/CTG interconnect block (PTR refines CTCN2 vs CT163)
            // - 203.12.200..=205, 203.33.8..=10, 183.91.48..=51: AS23764 / CTHKI-HK APAC transit
            // - 5.154.128.0/19 & 79.139.0.0/20: CTE-NET / CTGNET-DE Europe transit (RIPE RDAP)
            [69, 194, 160..=175, _]
            | [63, 140, 0..=15, _]
            | [203, 144, 97..=106, _]
            | [203, 22, 176..=183, _]
            | [203, 12, 200..=205, _]
            | [203, 33, 8..=10, _]
            | [183, 91, 48..=51, _]
            | [5, 154, 128..=159, _]
            | [79, 139, 0..=15, _] => Some(Ctg),
            // 210.78.0/19 (unannounced UNICOM-CN) and 210.14.160.0-210.14.255.255 (contiguous APNIC
            // UNICOM-CN allocation: 160..=191 unannounced CUII transit, 192..=255 AS9929) are CUII ranges;
            // the remaining blocks in 210.78/16 and 210.14/16 include non-Unicom networks.
            // https://rdap.apnic.net/ip/210.78.28.161  https://rdap.apnic.net/ip/210.14.161.62
            // https://stat.ripe.net/data/announced-prefixes/data.json?resource=AS9929
            [218, 105, ..] | [210, 51, ..] | [210, 78, 0..=31, _] | [210, 14, 160..=255, _] => {
                Some(Unicom9929)
            }
            [219, 158, ..] => Some(Unicom4837),
            // Match specific AS58807 (CMIN2) prefixes before the broader AS58453 (CMI) allocations.
            // https://stat.ripe.net/data/announced-prefixes/data.json?resource=AS58807
            // https://rdap.apnic.net/ip/223.118.0.0  https://rdap.apnic.net/ip/223.121.0.0
            [223, 120, 128..=255, _]
            | [223, 118, 32, _]
            | [223, 119, 8..=15 | 26..=29 | 32 | 34..=37 | 74..=75 | 88..=89 | 100 | 252..=253, _] => {
                Some(Cmin2)
            }
            [223, 118..=120, ..] | [223, 121, 0..=127, _] => Some(Cmi),
            _ => None,
        },
        IpAddr::V6(v6) => match v6.segments() {
            [0x240e, 0, 0xa, ..] | [0x2400, 0x9380, 0x8000..=0x8fff, ..] => Some(ChinaNet),
            // Match specific AS23764 (CTGNet) IPv6 ranges before broader AS4809 PoP blocks.
            [0x2400, 0x9380, 0x9002 | 0x9115 | 0x9116 | 0x9206 | 0xa000..=0xafff, ..]
            | [0x240e, 0x97d, 0x8000, ..]
            | [0x2804, 0x1e48, 0x9000..=0x9fff, ..]
            | [0x2a04, 0xf580, 0x9001 | 0x9090, ..]
            | [0x2a04, 0xf581, ..] => Some(Ctg),
            [0x240e, 0xeb, 0xe800..=0xf7ff, ..]
            | [0x240e, 0xf6, 0x8002 | 0x8003, ..]
            | [0x240e, 0xff, 0xc020..=0xc0ff, ..]
            | [0x2400, 0x9380, 0x9000..=0x9fff, ..]
            | [0x2605, 0x9d80, 0x9000..=0x9fff, ..]
            | [0x2a04, 0xf580, 0x9010..=0x908f, ..]
            | [0x2c0f, 0xf7a8, 0x9041, ..] => Some(Cn2),
            [0x2c0f, 0xf7a8, ..] => Some(Ctg),
            [0x2408, 0x8120, 1 | 2 | 0x7000..=0x7fff, ..] => Some(Unicom9929),
            [0x2408, 0x8000, 2 | 0xda01, ..] => Some(Unicom4837),
            [0x2402, 0x4f00, 0xf000..=0xffff, ..] => Some(Cmin2),
            [0x2402, 0x4f00, ..] => Some(Cmi),
            _ => None,
        },
    }
}

/// Inspects lowercase PTR hostnames for China Telecom Global's standardized interconnect naming
/// (`ctcn2.<country>.<city>.ctgnet`, `ct163.<country>.<city>.ctgnet`, `*.ctgnet`).
/// Returns `(backbone, is_explicit_ct163)`.
fn ptr_backbone(names: &[String]) -> Option<(Backbone, bool)> {
    let mut has_ctcn2 = false;
    let mut has_ct163 = false;
    let mut has_ctg = false;
    for raw in names {
        let name = raw.trim_end_matches('.');
        if name.ends_with(".ctgnet") {
            has_ctg = true;
            if name.starts_with("ctcn2.") {
                has_ctcn2 = true;
            } else if name.starts_with("ct163.") {
                has_ct163 = true;
            }
        }
    }
    if has_ctcn2 && !has_ct163 {
        Some((Backbone::Cn2, false))
    } else if has_ct163 && !has_ctcn2 {
        Some((Backbone::ChinaNet, true))
    } else if has_ctg {
        Some((Backbone::Ctg, false))
    } else {
        None
    }
}

fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let [a, b, ..] = v4.octets();
            !matches!(
                (a, b),
                (0, _)
                    | (10, _)
                    | (100, 64..=127)
                    | (127, _)
                    | (169, 254)
                    | (172, 16..=31)
                    | (192, 168)
                    | (198, 18..=19)
                    | (224..=255, _)
            )
        }
        IpAddr::V6(v6) => {
            let [s0, ..] = v6.segments();
            !(v6.is_unspecified()
                || v6.is_loopback()
                || (s0 & 0xfe00) == 0xfc00
                || (s0 & 0xffc0) == 0xfe80
                || (s0 & 0xff00) == 0xff00)
        }
    }
}

fn is_mixed_ctg_interconnect(ip: IpAddr) -> bool {
    matches!(ip, IpAddr::V4(v4) if matches!(v4.octets(), [203, 22, 176..=183, _]))
}

/// Selects intermediate public hops where reverse DNS can refine mixed CTGNet interconnects
/// (`CTCN2` vs `CT163`) or identify newly allocated regional CTGNet PoPs.
/// Prioritizes mixed interconnect hops first, other CTGNet hops second, then border-nearest
/// unclassified public hops so long international traces never starve the query cap.
pub(super) fn ptr_candidates(hops: &[Option<IpAddr>], destination: IpAddr) -> Vec<IpAddr> {
    let mut mixed = Vec::new();
    let mut ctg = Vec::new();
    let mut unknown = Vec::new();
    let mut seen = HashSet::new();
    for &ip in hops.iter().flatten().filter(|ip| **ip != destination && is_public_ip(**ip)) {
        if !seen.insert(ip) {
            continue;
        }
        if is_mixed_ctg_interconnect(ip) {
            mixed.push(ip);
        } else {
            match backbone(ip) {
                Some(Backbone::Ctg) => ctg.push(ip),
                None => unknown.push(ip),
                Some(_) => {}
            }
        }
    }
    unknown.reverse();
    mixed.extend(ctg);
    mixed.extend(unknown);
    mixed
}

pub(super) fn compatible_labels(left: &str, right: &str) -> bool {
    matches!((left, right), ("CTG", "CN2 GIA" | "CN2 GT") | ("CN2 GIA" | "CN2 GT", "CTG"))
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Evidence {
    Unknown,
    Access,
    Backbone,
}

/// Prefix-only classifier used during probe selection before PTR enrichment.
pub(super) fn classify(
    hops: &[Option<IpAddr>],
    destination: IpAddr,
    reached: bool,
) -> (&'static str, bool, Evidence) {
    classify_with_ptrs(hops, destination, reached, &HashMap::new())
}

/// The destination's access network says nothing about which international transit carried a packet.
/// A missing TTL can hide a 163 handoff even in an otherwise convincing sequence of CN2 routers.
pub(super) fn classify_with_ptrs(
    hops: &[Option<IpAddr>],
    destination: IpAddr,
    reached: bool,
    ptrs: &HashMap<IpAddr, Vec<String>>,
) -> (&'static str, bool, Evidence) {
    use Backbone::*;
    let mut observed = Vec::new();
    let mut access = None;
    let mut cn2_interfaces = HashSet::new();
    let mut ctg_to_163 = false;

    for &ip in hops.iter().flatten().filter(|ip| **ip != destination) {
        let resolved = ptrs
            .get(&ip)
            .and_then(|names| ptr_backbone(names))
            .or_else(|| backbone(ip).map(|net| (net, false)));
        if let Some((net, explicit_ct163)) = resolved {
            if explicit_ct163 {
                ctg_to_163 = true;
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

    // CTGNet (AS23764) is China Telecom Global's international carrier feeding either CN2 or 163.
    // When CN2 is also observed, CN2 supersedes CTG without conflict. When an explicit CT163
    // handoff is observed without CN2, CTGNet exited to 163 rather than premium CN2/CTG.
    let has_cn2 = observed.contains(&Cn2);
    let ignore_ctg = has_cn2 || ctg_to_163;
    let mut transit = observed
        .iter()
        .filter(|net| !matches!(net, ChinaNet | Unicom4837 | Cmi) && !(ignore_ctg && matches!(net, Ctg)));
    let premium = transit.next();
    let non_ignored_ordinary = || observed.iter().filter(|net| !(ignore_ctg && matches!(net, Ctg))).count();
    let conflict = transit.next().is_some() || (premium.is_none() && non_ignored_ordinary() > 1);
    let incomplete = conflict || !reached || hops.contains(&None);

    let first_non_ignored = observed.iter().find(|net| !(ignore_ctg && matches!(net, Ctg)));
    let label = match premium.or(first_non_ignored) {
        Some(Cn2) => {
            let cn2_pos = observed.iter().position(|&n| n == Cn2);
            let chinanet_pos = observed.iter().position(|&n| n == ChinaNet);
            match (cn2_pos, chinanet_pos) {
                // 163 before CN2 on the return leg means international/upstream transit used 163.
                (Some(c), Some(n)) if n < c => "CN2 GT",
                // CN2 before 163 means international border crossed on CN2 with domestic 163 delivery.
                (Some(_), Some(_)) => return ("CN2 GIA", true, Evidence::Backbone),
                _ => return ("CN2 GIA", incomplete || cn2_interfaces.len() < 2, Evidence::Backbone),
            }
        }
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

    fn ptrs(entries: &[(&str, &[&str])]) -> HashMap<IpAddr, Vec<String>> {
        entries
            .iter()
            .map(|(ip, names)| (ip.parse().unwrap(), names.iter().map(|s| (*s).to_owned()).collect()))
            .collect()
    }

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
    fn hong_kong_ctgnet_to_cn2_and_domestic_163_is_cn2_gia() {
        let destination = "106.126.9.196".parse().unwrap();
        let hops = [
            None,
            Some("10.1.0.21".parse().unwrap()),
            Some("203.144.98.185".parse().unwrap()),
            Some("69.194.169.205".parse().unwrap()),
            Some("69.194.166.250".parse().unwrap()),
            Some("203.22.178.94".parse().unwrap()),
            None,
            Some("202.97.90.30".parse().unwrap()),
            None,
            Some("202.97.103.10".parse().unwrap()),
            Some("117.27.253.70".parse().unwrap()),
        ];
        let resolved = ptrs(&[
            ("69.194.169.205", &["cn.hkg.ctgnet"]),
            ("203.22.178.94", &["ctcn2.cn.can.ctgnet", "ctcn2.cn.hkg.ctgnet"]),
        ]);
        let (label, inferred, _) = classify_with_ptrs(&hops, destination, false, &resolved);
        assert_eq!((label, inferred), ("CN2 GIA", true));

        // Without PTR, CTGNet core hops still classify as CTG rather than ordinary 163.
        let (fallback, inferred, _) = classify(&hops, destination, false);
        assert_eq!((fallback, inferred), ("CTG", true));
    }

    #[test]
    fn hong_kong_ctgnet_to_explicit_ct163_is_163() {
        let destination = "106.126.9.196".parse().unwrap();
        let hops = [
            Some("203.144.98.185".parse().unwrap()),
            Some("69.194.169.205".parse().unwrap()),
            Some("203.22.178.165".parse().unwrap()),
            Some("202.97.90.30".parse().unwrap()),
            Some(destination),
        ];
        let resolved =
            ptrs(&[("69.194.169.205", &["cn.hkg.ctgnet"]), ("203.22.178.165", &["ct163.cn.hkg.ctgnet"])]);
        let (label, inferred, _) = classify_with_ptrs(&hops, destination, true, &resolved);
        assert_eq!((label, inferred), ("163", false));
    }

    #[test]
    fn frankfurt_ctgnet_to_cn2_stays_cn2_gia_without_conflict() {
        let destination = "121.204.232.240".parse().unwrap();
        let hops = [
            Some("5.154.154.25".parse().unwrap()),
            Some("5.154.156.50".parse().unwrap()),
            Some("59.43.247.185".parse().unwrap()),
            Some("59.43.80.145".parse().unwrap()),
            Some(destination),
        ];
        let resolved = ptrs(&[("5.154.154.25", &["fr.par.ctgnet"])]);
        let (label, inferred, _) = classify_with_ptrs(&hops, destination, true, &resolved);
        assert_eq!((label, inferred), ("CN2 GIA", false));
    }

    #[test]
    fn global_regions_three_carriers_regression() {
        let dest = "106.126.9.196".parse().unwrap();
        // Singapore / Tokyo / Frankfurt CTCN2 interconnects recognized purely via PTR even on new IPs.
        for (ip, host) in [
            ("198.51.100.10", "ctcn2.sg.sgp.ctgnet"),
            ("198.51.100.11", "ctcn2.jp.tyo.ctgnet"),
            ("198.51.100.12", "ctcn2.de.frk.ctgnet"),
        ] {
            let hops = [Some(ip.parse().unwrap()), Some("202.97.90.30".parse().unwrap()), Some(dest)];
            let resolved = ptrs(&[(ip, &[host])]);
            let (label, inferred, _) = classify_with_ptrs(&hops, dest, true, &resolved);
            assert_eq!((label, inferred), ("CN2 GIA", true), "{host}");
        }
        // Hong Kong Unicom 9929 with 210.14.161.62 -> 219.158 handoff.
        let hk_cu = [
            Some("43.252.86.49".parse().unwrap()),
            Some("202.77.18.161".parse().unwrap()),
            Some("218.105.11.89".parse().unwrap()),
            Some("210.14.161.62".parse().unwrap()),
            None,
            Some("219.158.108.202".parse().unwrap()),
        ];
        assert_eq!(classify(&hk_cu, dest, false).0, "9929");
        // Ordinary US / ES / CA 163 routes remain 163 without false positives.
        let us_163 = [
            Some("213.248.81.42".parse().unwrap()),
            Some("218.30.54.181".parse().unwrap()),
            Some("202.97.60.209".parse().unwrap()),
            Some(dest),
        ];
        assert_eq!(classify(&us_163, dest, true).0, "163");
    }

    #[test]
    fn ptr_candidates_prioritize_mixed_ctg_and_border_hops() {
        let dest = "106.126.9.196".parse().unwrap();
        let hops = [
            Some("10.1.0.21".parse().unwrap()),
            Some("154.54.1.1".parse().unwrap()),
            Some("203.144.98.185".parse().unwrap()),
            Some("203.22.178.94".parse().unwrap()),
            Some("202.97.90.30".parse().unwrap()),
            Some("117.27.253.70".parse().unwrap()),
            Some(dest),
        ];
        assert_eq!(
            ptr_candidates(&hops, dest),
            vec![
                "203.22.178.94".parse::<IpAddr>().unwrap(),
                "203.144.98.185".parse::<IpAddr>().unwrap(),
                "117.27.253.70".parse::<IpAddr>().unwrap(),
                "154.54.1.1".parse::<IpAddr>().unwrap(),
            ]
        );
    }

    #[test]
    fn backbone_handoffs_holes_and_access_only_evidence() {
        let dest = "2408:8888::8".parse().unwrap();
        for (trace, reached, expected) in [
            ("59.43.1.2", true, ("CN2 GIA", true)),
            ("59.43.1.2 59.43.2.3", true, ("CN2 GIA", false)),
            ("59.43.1.2 * 59.43.2.3", true, ("CN2 GIA", true)),
            ("59.43.1.2 59.43.2.3", false, ("CN2 GIA", true)),
            ("59.43.1.2 59.43.2.3 202.97.2.1", true, ("CN2 GIA", true)),
            ("59.43.1.2 59.43.2.3 210.51.1.1", true, ("CN2 GIA", true)),
            ("* 202.97.2.1 59.43.1.2", false, ("CN2 GT", true)),
            ("202.97.2.1 59.43.1.2 210.51.1.1", true, ("CN2 GT", true)),
            ("210.51.1.1 202.97.2.1 59.43.1.2", true, ("9929", true)),
            ("219.158.1.2 202.97.2.1", true, ("4837", true)),
            ("202.97.138.10 59.43.1.2", true, ("CN2 GIA", true)),
            ("202.97.192.10", true, ("4837", true)),
            ("* 202.97.1.1", false, ("163", true)),
            ("* 69.194.172.1", false, ("CTG", true)),
            ("69.194.165.1", true, ("CTG", false)),
            ("69.194.169.205", true, ("CTG", false)),
            ("63.140.7.37", true, ("CTG", false)),
            ("203.144.98.185", true, ("CTG", false)),
            ("203.144.96.1", true, ("unknown", false)),
            ("203.144.107.1", true, ("unknown", false)),
            ("203.33.8.1", true, ("CTG", false)),
            ("203.33.7.1", true, ("unknown", false)),
            ("183.91.50.1", true, ("CTG", false)),
            ("5.154.154.25", true, ("CTG", false)),
            ("5.154.160.1", true, ("unknown", false)),
            ("79.139.15.1", true, ("CTG", false)),
            ("79.139.16.1", true, ("unknown", false)),
            ("* 218.105.1.1 210.51.1.1 219.158.1.1", false, ("9929", true)),
            ("218.105.1.1 223.120.128.0", true, ("9929", true)),
            ("210.78.0.1", true, ("9929", false)),
            ("210.78.31.255", true, ("9929", false)),
            ("210.78.32.0", true, ("unknown", false)),
            ("210.78.134.1", true, ("unknown", false)),
            ("210.78.160.1", true, ("unknown", false)),
            ("210.14.159.255", true, ("unknown", false)),
            ("210.14.160.1", true, ("9929", false)),
            ("210.14.161.62", true, ("9929", false)),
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
            ("223.119.30.0", true, ("CMI", false)),
            ("223.119.31.255", true, ("CMI", false)),
            ("223.119.32.1", true, ("CMIN2", false)),
            ("223.119.33.1", true, ("CMI", false)),
            ("223.119.34.1", true, ("CMIN2", false)),
            ("223.119.74.1", true, ("CMIN2", false)),
            ("223.119.88.1", true, ("CMIN2", false)),
            ("223.119.100.1", true, ("CMIN2", false)),
            ("223.119.252.1", true, ("CMIN2", false)),
            ("223.121.127.255", true, ("CMI", false)),
            ("223.121.128.0", true, ("unknown", false)),
            ("2402:4f00:f000::1", true, ("CMIN2", false)),
            ("2402:4f00:2000::1", true, ("CMI", false)),
            ("2408:8120:1::1", true, ("9929", false)),
            ("240e:eb:e801::1", true, ("CN2 GIA", true)),
            ("240e:0:a::1 240e:eb:e801::1", true, ("CN2 GT", false)),
            ("2400:9380:9050::1", true, ("CN2 GIA", true)),
            ("2605:9d80:9003::1", true, ("CN2 GIA", true)),
            ("2a04:f580:9010::1", true, ("CN2 GIA", true)),
            ("2400:9380:a028::1", true, ("CTG", false)),
            ("2400:9380:a014::1", true, ("CTG", false)),
            ("2a04:f581:110b::1", true, ("CTG", false)),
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
