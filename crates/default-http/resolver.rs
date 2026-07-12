//! Custom DNS resolver interface and implementations.

use std::{alloc::Allocator, net::SocketAddr};

use default_system::{Deadline, System};
use serde::{
    Deserialize,
    de::{DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor},
};

use crate::{
    client::Client,
    deadline::DeadlineNetwork,
    error::{HttpError, ParseError, Result},
};

const MAX_RESOLVED_ADDRESSES: usize = 32;

/// A DNS resolver capability: resolves a hostname into IP addresses.
pub trait Resolve<A: Allocator> {
    /// Resolves `host` and `port` into a list of socket addresses under one absolute `deadline`.
    fn resolve(
        &self,
        system: &dyn System,
        host: &str,
        port: u16,
        deadline: Deadline,
        allocator: A,
    ) -> Result<Vec<SocketAddr, A>>;
}

/// The default system DNS resolver using `getaddrinfo` via `Network::resolve`.
pub struct GaiResolver;

impl<A: Allocator + Clone> Resolve<A> for GaiResolver {
    fn resolve(
        &self,
        system: &dyn System,
        host: &str,
        port: u16,
        deadline: Deadline,
        allocator: A,
    ) -> Result<Vec<SocketAddr, A>> {
        let mut vec = Vec::new_in(allocator);
        vec.try_reserve_exact(MAX_RESOLVED_ADDRESSES)
            .map_err(|_| HttpError::AllocationFailed)?;
        let network = DeadlineNetwork::new(system, deadline, crate::TimeoutPhase::Resolve);
        default_contract::Network::resolve(&network, host, port, &mut |addr| {
            if vec.len() < MAX_RESOLVED_ADDRESSES {
                vec.push(addr);
            }
        })
        .map_err(HttpError::from)?;
        Ok(vec)
    }
}

/// DNS-over-HTTPS (DoH) resolver, querying Cloudflare's JSON DoH endpoint.
pub struct DohResolver<A: Allocator + Clone> {
    client: Client<A>,
    url_pattern: default_contract::String<A>,
}

/// Origin base (`scheme://host[:port]`) from a DoH URL pattern containing `{host}`.
fn doh_base_from_pattern(url_pattern: &str) -> Result<String> {
    let sample = url_pattern.replace("{host}", "placeholder.invalid");
    let url = default_url::Url::parse(&sample).map_err(|_| HttpError::InvalidUrl)?;
    let (secure, scheme_port) = match url.scheme() {
        "http" => (false, 80u16),
        "https" => (true, 443u16),
        _ => return Err(HttpError::UnsupportedScheme),
    };
    let host = url.host_str().ok_or(HttpError::InvalidUrl)?;
    let port = url.port().unwrap_or(scheme_port);
    let default_port = (secure && port == 443) || (!secure && port == 80);
    let scheme = if secure { "https" } else { "http" };
    if default_port {
        Ok(format!("{scheme}://{host}"))
    } else {
        Ok(format!("{scheme}://{host}:{port}"))
    }
}

impl<A: Allocator + Clone> DohResolver<A> {
    /// Creates a DoH resolver with a custom DoH server URL pattern and allocator.
    pub fn with_url_and_tls_in(
        url_pattern: &str,
        tls_config: std::sync::Arc<rustls::ClientConfig>,
        allocator: A,
    ) -> Result<Self> {
        let url_pattern = default_contract::String::try_from_str_in(url_pattern, allocator.clone())
            .map_err(|_| HttpError::AllocationFailed)?;
        let base = doh_base_from_pattern(url_pattern.as_str())?;
        let resolver: std::rc::Rc<dyn Resolve<A>, A> =
            std::rc::Rc::try_new_in(GaiResolver, allocator.clone())
                .map_err(|_| HttpError::AllocationFailed)?;
        // DoH nests HTTP inside one frame; use a worker-local client (not process-shared).
        let client = Client::with_resolver_and_config_in(
            &base,
            resolver,
            crate::client::Config::default().with_tls_config(Some(tls_config)),
            allocator,
        )?;
        Ok(Self {
            client,
            url_pattern,
        })
    }
}

struct DohResponse<A: Allocator> {
    status: i32,
    addresses: Vec<SocketAddr, A>,
}

#[derive(Deserialize)]
struct DohAnswer<'a> {
    #[serde(rename = "type")]
    type_code: u16,
    #[serde(borrow)]
    data: &'a str,
}

#[derive(Deserialize)]
#[serde(field_identifier)]
enum DohField {
    #[serde(rename = "Status")]
    Status,
    #[serde(rename = "Answer")]
    Answer,
    #[serde(other)]
    Ignore,
}

struct AnswersSeed<A> {
    allocator: A,
    port: u16,
}

impl<'de, A: Allocator + Clone> DeserializeSeed<'de> for AnswersSeed<A> {
    type Value = Vec<SocketAddr, A>;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        deserializer.deserialize_seq(AnswersVisitor {
            allocator: self.allocator,
            port: self.port,
        })
    }
}

struct AnswersVisitor<A> {
    allocator: A,
    port: u16,
}

impl<'de, A: Allocator + Clone> Visitor<'de> for AnswersVisitor<A> {
    type Value = Vec<SocketAddr, A>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a DNS-over-HTTPS answer array")
    }

    fn visit_seq<S: SeqAccess<'de>>(
        self,
        mut seq: S,
    ) -> std::result::Result<Self::Value, S::Error> {
        let mut addresses = Vec::new_in(self.allocator);
        addresses
            .try_reserve_exact(MAX_RESOLVED_ADDRESSES)
            .map_err(|_| serde::de::Error::custom("DNS address allocation failed"))?;
        while let Some(answer) = seq.next_element::<DohAnswer<'de>>()? {
            if matches!(answer.type_code, 1 | 28)
                && let Ok(ip) = answer.data.parse::<std::net::IpAddr>()
            {
                addresses.push(SocketAddr::new(ip, self.port));
                if addresses.len() == MAX_RESOLVED_ADDRESSES {
                    break;
                }
            }
        }
        Ok(addresses)
    }
}

struct DohSeed<A> {
    allocator: A,
    port: u16,
}

impl<'de, A: Allocator + Clone> DeserializeSeed<'de> for DohSeed<A> {
    type Value = DohResponse<A>;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        deserializer.deserialize_map(DohVisitor {
            allocator: self.allocator,
            port: self.port,
        })
    }
}

struct DohVisitor<A> {
    allocator: A,
    port: u16,
}

impl<'de, A: Allocator + Clone> Visitor<'de> for DohVisitor<A> {
    type Value = DohResponse<A>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a DNS-over-HTTPS JSON response")
    }

    fn visit_map<M: MapAccess<'de>>(
        self,
        mut map: M,
    ) -> std::result::Result<Self::Value, M::Error> {
        let mut status = -1;
        let mut addresses = Vec::new_in(self.allocator.clone());
        while let Some(field) = map.next_key::<DohField>()? {
            match field {
                DohField::Status => status = map.next_value()?,
                DohField::Answer => {
                    addresses = map.next_value_seed(AnswersSeed {
                        allocator: self.allocator.clone(),
                        port: self.port,
                    })?;
                }
                DohField::Ignore => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(DohResponse { status, addresses })
    }
}

impl<A: Allocator + Clone> Resolve<A> for DohResolver<A> {
    fn resolve(
        &self,
        system: &dyn System,
        host: &str,
        port: u16,
        deadline: Deadline,
        allocator: A,
    ) -> Result<Vec<SocketAddr, A>> {
        // Allocation-only IP/bootstrap paths are still part of the resolve operation: an
        // already-expired caller budget must be rejected before even these fast paths succeed.
        crate::deadline::remaining(system, deadline, crate::TimeoutPhase::Resolve)
            .map_err(HttpError::from)?;

        // If the host is already an IP address, parse it directly
        if let Ok(ip) = host.parse::<std::net::IpAddr>() {
            let mut vec = Vec::new_in(allocator);
            vec.try_reserve_exact(1)
                .map_err(|_| HttpError::AllocationFailed)?;
            vec.push(SocketAddr::new(ip, port));
            return Ok(vec);
        }

        // Bootstrap: our internal client resolves the DoH server host.
        // If we query the DoH server itself, intercept it and return its known IP address.
        // This avoids recursive DNS resolution when establishing the DoH HTTPS connection.
        if host == "cloudflare-dns.com" {
            let bootstrap_ip = "1.1.1.1".parse::<std::net::IpAddr>().unwrap();
            let mut vec = Vec::new_in(allocator);
            vec.try_reserve_exact(1)
                .map_err(|_| HttpError::AllocationFailed)?;
            vec.push(SocketAddr::new(bootstrap_ip, port));
            return Ok(vec);
        }

        let mut addresses = Vec::new_in(allocator.clone());
        addresses
            .try_reserve_exact(MAX_RESOLVED_ADDRESSES)
            .map_err(|_| HttpError::AllocationFailed)?;
        let has_type = self.url_pattern.contains("type=");
        let types: &[&str] = if has_type {
            &[""]
        } else {
            &["&type=A", "&type=AAAA"]
        };
        let mut last_transport_error = None;

        for t in types {
            let mut url = default_contract::String::new_in(allocator.clone());
            let mut rest: &str = &self.url_pattern;
            while let Some(index) = rest.find("{host}") {
                url.try_push_str(&rest[..index])
                    .and_then(|()| url.try_push_str(host))
                    .map_err(|_| HttpError::AllocationFailed)?;
                rest = &rest[index + "{host}".len()..];
            }
            url.try_push_str(rest)
                .and_then(|()| url.try_push_str(t))
                .map_err(|_| HttpError::AllocationFailed)?;

            let mut response = match self
                .client
                .get(&url)?
                .header("accept", "application/dns-json")?
                .send(system, deadline)
            {
                Ok(resp) => resp,
                Err(HttpError::Timeout(_)) => {
                    return Err(HttpError::Timeout(crate::TimeoutPhase::Resolve));
                }
                Err(error) => {
                    last_transport_error = Some(error);
                    continue;
                }
            };

            if response.status() != 200 {
                continue;
            }

            let body_bytes = match response.bytes_in(system, allocator.clone()) {
                Ok(bytes) => bytes,
                Err(HttpError::Timeout(_)) => {
                    return Err(HttpError::Timeout(crate::TimeoutPhase::Resolve));
                }
                Err(error) => {
                    last_transport_error = Some(error);
                    continue;
                }
            };

            let mut deserializer = serde_json::Deserializer::from_slice(&body_bytes);
            let doh_res = match (DohSeed {
                allocator: allocator.clone(),
                port,
            })
            .deserialize(&mut deserializer)
            {
                Ok(res) => res,
                Err(_) => continue,
            };

            if doh_res.status != 0 {
                continue;
            }

            for address in doh_res.addresses {
                if addresses.len() == MAX_RESOLVED_ADDRESSES {
                    break;
                }
                addresses.push(address);
            }
        }

        if addresses.is_empty() {
            // A transport error may have arrived just before the absolute deadline and an
            // alternative query may have consumed the rest of the budget. Prefer the outer
            // resolve timeout once it has actually elapsed; otherwise retain the last concrete
            // transport error instead of collapsing a single-type DoH failure into Parse.
            crate::deadline::remaining(system, deadline, crate::TimeoutPhase::Resolve)
                .map_err(HttpError::from)?;
            if let Some(error) = last_transport_error {
                return Err(error);
            }
            // No usable A/AAAA answers — surface as parse failure of the DoH payload.
            let _ = host;
            return Err(HttpError::Parse(ParseError::Malformed));
        }

        Ok(addresses)
    }
}
