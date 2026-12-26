mod classify;
#[cfg(target_os = "linux")]
mod linux;
mod ptr;

use std::net::IpAddr;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use futures_util::stream::{FuturesUnordered, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::task::JoinSet;
use tokio::time::Instant;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Carrier {
    Ct,
    Cu,
    Cm,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(super) enum Family {
    V4,
    V6,
}

impl Family {
    pub(super) fn matches(self, ip: IpAddr) -> bool {
        ip.is_ipv6() == (self == Self::V6) && ip == ip.to_canonical()
    }
}

#[derive(Clone, Debug, Deserialize)]
struct Target {
    carrier: Carrier,
    family: Family,
    host: String,
}

#[derive(Deserialize)]
struct Targets {
    generation: Option<u64>,
    interval_secs: u32,
    targets: [Target; 6],
}

impl Targets {
    fn parse(params: serde_json::Value) -> anyhow::Result<Self> {
        anyhow::ensure!(params.is_object(), "route.targets must be an object");
        let config: Self = serde_json::from_value(params)?;
        anyhow::ensure!(config.interval_secs > 0, "route interval is zero");
        for (i, t) in config.targets.iter().enumerate() {
            if let Ok(ip) = t.host.parse::<IpAddr>() {
                anyhow::ensure!(t.family.matches(ip), "route target address family mismatch");
            }
            anyhow::ensure!(!t.host.is_empty() && t.host.len() <= 254, "invalid route host");
            anyhow::ensure!(
                !config.targets[..i].iter().any(|p| (p.carrier, p.family) == (t.carrier, t.family)),
                "repeated route target"
            );
        }
        Ok(config)
    }
}

#[derive(Serialize)]
struct Reading {
    carrier: Carrier,
    family: Family,
    route: Option<&'static str>,
    inferred: bool,
    hops: Vec<String>,
    error: Option<&'static str>,
}

#[derive(Default)]
struct Trace {
    hops: Vec<Option<IpAddr>>,
    reached: bool,
    conflict: bool,
    error: Option<&'static str>,
}

async fn probe(target: Target) -> Reading {
    let mut reading = Reading {
        carrier: target.carrier,
        family: target.family,
        route: None,
        inferred: false,
        hops: Vec::new(),
        error: None,
    };
    // Let the kernel check the resolved route. The reported interface list may omit a working tunnel.
    let resolved =
        tokio::time::timeout(Duration::from_secs(3), tokio::net::lookup_host((target.host.as_str(), 0)))
            .await;
    let mut candidates = Vec::new();
    for addr in resolved.ok().and_then(Result::ok).into_iter().flatten() {
        if target.family.matches(addr.ip()) && !candidates.contains(&addr.ip()) {
            candidates.push(addr.ip());
            if candidates.len() == 3 {
                break;
            }
        }
    }
    if candidates.is_empty() {
        reading.error = Some("dns_error");
        return reading;
    }
    #[cfg(target_os = "linux")]
    let (destination, trace) = linux::trace(&candidates).await;
    #[cfg(not(target_os = "linux"))]
    let (destination, trace) =
        (candidates[0], Trace { error: Some("unsupported_platform"), ..Trace::default() });
    if trace.hops.iter().any(Option::is_some) {
        let ptr_targets = classify::ptr_candidates(&trace.hops, destination);
        let ptrs = ptr::lookup_many(&ptr_targets).await;
        let (label, inferred, _) =
            classify::classify_with_ptrs(&trace.hops, destination, trace.reached, &ptrs);
        if trace.reached || label != "unknown" {
            reading.route = Some(label);
            reading.inferred = inferred || trace.conflict;
        }
    }
    reading.hops =
        trace.hops.into_iter().map(|h| h.map_or_else(|| "*".into(), |ip| ip.to_string())).collect();
    reading.error = trace.error;
    reading
}

#[derive(Default)]
pub(super) struct Schedule {
    config: Option<Targets>,
    due: Option<Instant>,
    request_id: Option<String>,
    running: JoinSet<serde_json::Value>,
}

impl Schedule {
    pub fn configure(&mut self, params: serde_json::Value) -> anyhow::Result<()> {
        // A replacement revokes the old targets even if parsing fails. Drop the running batch first.
        *self = Self::default();
        let config = Targets::parse(params)?;
        self.due = Some(Instant::now() + jitter(config.interval_secs.min(30)));
        self.config = Some(config);
        Ok(())
    }

    pub fn run(&mut self, params: &serde_json::Value) {
        let (Some(config), Some(run)) = (&self.config, params.as_object()) else { return };
        if config.generation != params["generation"].as_u64() {
            return;
        }
        let request_id = params["request_id"].as_str();
        if !run.is_empty() && request_id.is_none_or(|id| id.is_empty() || id.len() > 64) {
            return;
        }
        self.request_id = request_id.map(str::to_owned);
        self.running = JoinSet::new();
        self.due = Some(Instant::now());
    }

    /// Polled alongside metrics. Dropping the session drops the JoinSet and all six sockets.
    pub async fn next(&mut self) -> serde_json::Value {
        loop {
            if let Some(result) = self.running.join_next().await {
                if let Ok(report) = result {
                    return report;
                }
                continue;
            }
            let (Some(config), Some(due)) = (&self.config, self.due) else {
                return std::future::pending().await;
            };
            tokio::time::sleep_until(due).await;
            let interval = Duration::from_secs(config.interval_secs.into());
            self.due = Some(Instant::now() + interval + jitter((config.interval_secs / 10).min(300)));
            let targets = config.targets.clone();
            let generation = config.generation;
            let request_id = self.request_id.take();
            self.running.spawn(async move {
                let probes: FuturesUnordered<_> = targets.into_iter().map(probe).collect();
                let results = probes.collect::<Vec<_>>().await;
                let tested_at = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
                serde_json::json!({"generation":generation,"request_id":request_id,"tested_at": tested_at, "results": results})
            });
        }
    }
}

fn jitter(seconds: u32) -> Duration {
    Duration::from_millis(u64::from(rand::random::<u32>()) % (u64::from(seconds) * 1_000 + 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn a_routable_ipv6_target_is_probed_even_without_an_advertised_address() {
        if std::net::UdpSocket::bind((std::net::Ipv6Addr::LOCALHOST, 0)).is_err() {
            return;
        }
        let target = Target { carrier: Carrier::Ct, family: Family::V6, host: "::1".into() };
        let reading = probe(target).await;
        assert_eq!(reading.hops, ["::1"]);
        assert_eq!(reading.error, None);
    }

    #[tokio::test]
    async fn targets_and_run_use_the_rpc_wire_shapes() {
        let targets: Vec<_> = ["v4", "v6"]
            .into_iter()
            .flat_map(|family| {
                ["ct", "cu", "cm"]
                    .map(|carrier| json!({"family": family, "carrier": carrier, "host": "invalid port:99"}))
            })
            .collect();
        let params = json!({"interval_secs":43200,"targets":targets});
        let mut schedule = Schedule::default();
        schedule.configure(params.clone()).unwrap();
        schedule.running.spawn(std::future::pending());
        schedule.configure(params.clone()).unwrap();
        assert!(schedule.running.is_empty());
        schedule.run(&json!({"request_id":"old"}));
        schedule.running.spawn(std::future::pending());
        let mut mapped = params.clone();
        mapped["targets"][3]["host"] = json!("::ffff:127.0.0.1");
        assert!(schedule.configure(mapped).is_err());
        schedule.run(&json!({}));
        assert!(schedule.running.is_empty());
        assert!(schedule.config.is_none() && schedule.due.is_none() && schedule.request_id.is_none());
        let mut duplicate = params.clone();
        duplicate["targets"][1] = params["targets"][0].clone();
        assert!(schedule.configure(duplicate).is_err());
        assert!(schedule.configure(json!({"interval_secs":0,"targets":[]})).is_err());
        schedule.configure(params.clone()).unwrap();
        schedule.run(&json!({}));
        let report = tokio::time::timeout(Duration::from_secs(5), schedule.next()).await.unwrap();
        assert_eq!(report["results"].as_array().unwrap().len(), 6);
        assert!(report["tested_at"].as_i64().unwrap() > 0);
        let mut tagged = params;
        tagged["generation"] = json!(9);
        schedule.configure(tagged).unwrap();
        schedule.run(&json!({"generation":8,"request_id":"old"}));
        assert!(schedule.request_id.is_none());
        schedule.run(&json!({"generation":9,"request_id":"now"}));
        schedule.run(&json!({}));
        let manual = schedule.next().await;
        assert_eq!(manual["generation"], 9);
        assert_eq!(manual["request_id"], "now");
        assert!(schedule.request_id.is_none());
        assert!(!Family::V6.matches("::ffff:192.0.2.1".parse().unwrap()));
        for item in report["results"].as_array().unwrap() {
            assert_eq!(item["error"], "dns_error");
            assert_eq!((item["route"].clone(), item["inferred"].clone()), (json!(null), json!(false)));
        }
    }
}
