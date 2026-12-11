mod classify;
#[cfg(target_os = "linux")]
mod linux;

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
enum Family {
    V4,
    V6,
}

#[derive(Clone, Debug, Deserialize)]
struct Target {
    carrier: Carrier,
    family: Family,
    host: String,
}

#[derive(Deserialize)]
struct Targets {
    interval_secs: u32,
    targets: [Target; 6],
}

impl Targets {
    fn parse(params: serde_json::Value) -> anyhow::Result<Self> {
        anyhow::ensure!(params.is_object(), "route.targets must be an object");
        let config: Self = serde_json::from_value(params)?;
        anyhow::ensure!(config.interval_secs > 0, "route interval is zero");
        for (i, t) in config.targets.iter().enumerate() {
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
    error: Option<&'static str>,
}

async fn probe(target: Target, has_ipv6: bool) -> Reading {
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
    let Some(destination) = resolved.ok().and_then(Result::ok).and_then(|mut addrs| {
        addrs.find(|addr| addr.is_ipv6() == (target.family == Family::V6)).map(|addr| addr.ip())
    }) else {
        reading.error = Some(if target.family == Family::V6 && !has_ipv6 { "no_ipv6" } else { "dns_error" });
        return reading;
    };
    #[cfg(target_os = "linux")]
    let trace = linux::trace(destination).await;
    #[cfg(not(target_os = "linux"))]
    let trace = Trace { error: Some("unsupported_platform"), ..Trace::default() };
    if trace.hops.iter().any(Option::is_some) {
        let (label, inferred) = classify::classify(&trace.hops, destination, trace.reached);
        if trace.reached || label != "unknown" {
            reading.route = Some(label);
            reading.inferred = inferred;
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
    running: JoinSet<serde_json::Value>,
}

impl Schedule {
    pub fn configure(&mut self, params: serde_json::Value) -> anyhow::Result<()> {
        let config = Targets::parse(params)?;
        // The hub also reissues the current targets before a manual run to retire the previous batch.
        self.running = JoinSet::new();
        self.due = Some(Instant::now() + jitter(config.interval_secs.min(30)));
        self.config = Some(config);
        Ok(())
    }

    pub fn run(&mut self, params: &serde_json::Value) {
        if params.as_object().is_some_and(|o| o.is_empty()) && self.config.is_some() {
            self.running = JoinSet::new();
            self.due = Some(Instant::now());
        }
    }

    /// Polled alongside metrics. Dropping the session drops the JoinSet and all six sockets.
    pub async fn next(&mut self, has_ipv6: bool) -> serde_json::Value {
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
            self.running.spawn(async move {
                let probes: FuturesUnordered<_> = targets.into_iter().map(|t| probe(t, has_ipv6)).collect();
                let results = probes.collect::<Vec<_>>().await;
                let tested_at = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
                serde_json::json!({"tested_at": tested_at, "results": results})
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
        let reading = probe(target, false).await;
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
        let mut duplicate = params.clone();
        duplicate["targets"][1] = params["targets"][0].clone();
        assert!(schedule.configure(duplicate).is_err());
        assert!(schedule.configure(json!({"interval_secs":0,"targets":[]})).is_err());
        schedule.run(&json!({}));
        let report = tokio::time::timeout(Duration::from_secs(5), schedule.next(false)).await.unwrap();
        assert_eq!(report["results"].as_array().unwrap().len(), 6);
        assert!(report["tested_at"].as_i64().unwrap() > 0);
        for item in report["results"].as_array().unwrap() {
            let error = if item["family"] == "v6" { "no_ipv6" } else { "dns_error" };
            assert_eq!(item["error"], error);
            assert_eq!((item["route"].clone(), item["inferred"].clone()), (json!(null), json!(false)));
        }
    }
}
