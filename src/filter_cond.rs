//! Foundational vector types owned by this crate: point ids, payloads and
//! the payload filter DSL.
//!
//! These definitions are deliberately duplicated from the host core crate: the
//! index-semantics copy lives here, the transport-semantics copy stays in
//! the main repository's core crate for the wire and query layers. The two
//! type families are converted mechanically at the sync-side backend
//! enumeration boundary.

use std::collections::HashMap;

use crate::error::VectorSearchError;

/// Payload attached to a vector point: a JSON object keyed by field name.
pub type Payload = HashMap<String, serde_json::Value>;

/// A scalar payload value (alias of `serde_json::Value`).
pub type PayloadValue = serde_json::Value;

/// Point identifier: numeric or UUID-shaped string.
#[derive(
    Debug,
    Clone,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    serde::Deserialize,
    utoipa::ToSchema,
)]
#[serde(untagged)]
pub enum PointId {
    Num(u64),
    Uuid(String),
}

impl From<u64> for PointId {
    fn from(v: u64) -> Self {
        Self::Num(v)
    }
}

impl From<String> for PointId {
    fn from(v: String) -> Self {
        // Numeric strings normalize to `Num` so an id round-trips through
        // its string form regardless of the wire encoding.
        if let Ok(n) = v.parse::<u64>() {
            Self::Num(n)
        } else {
            Self::Uuid(v)
        }
    }
}

impl From<&str> for PointId {
    fn from(v: &str) -> Self {
        Self::from(v.to_string())
    }
}

impl std::fmt::Display for PointId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Num(n) => write!(f, "{n}"),
            Self::Uuid(s) => write!(f, "{s}"),
        }
    }
}

impl PointId {
    /// Borrowed key conversion for the search tail: numeric ids parse
    /// without allocating, UUIDs allocate once. Same normalization as
    /// `From<String>`/`From<&str>` (numeric strings become `Num`), but the
    /// intermediate `String` is skipped so k=100 result assembly pays one
    /// allocation per UUID instead of one per hit.
    #[inline]
    pub fn from_key_str(s: &str) -> Self {
        if let Ok(n) = s.parse::<u64>() {
            Self::Num(n)
        } else {
            Self::Uuid(s.to_owned())
        }
    }
}

/// Declared schema of an indexed payload field.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, utoipa::ToSchema,
)]
pub enum PayloadSchemaType {
    Keyword,
    Integer,
    Float,
    Text,
    Bool,
    Geo,
    Datetime,
    Uuid,
}

impl PayloadSchemaType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Keyword => "keyword",
            Self::Integer => "integer",
            Self::Float => "float",
            Self::Text => "text",
            Self::Bool => "bool",
            Self::Geo => "geo",
            Self::Datetime => "datetime",
            Self::Uuid => "uuid",
        }
    }
}

/// Geographic point (`lat`, `lon` in degrees).
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
pub struct GeoPoint {
    pub lat: f64,
    pub lon: f64,
}

impl GeoPoint {
    pub fn new(lat: f64, lon: f64) -> Self {
        Self { lat, lon }
    }
}

/// Radius filter around a geographic center.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
pub struct GeoRadius {
    pub center: GeoPoint,
    /// Radius in meters.
    pub radius: f64,
}

impl GeoRadius {
    pub fn new(center: GeoPoint, radius: f64) -> Self {
        Self { center, radius }
    }
}

/// Lat/lon bounding-box filter.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
pub struct GeoBoundingBox {
    pub top_left: GeoPoint,
    pub bottom_right: GeoPoint,
}

impl GeoBoundingBox {
    pub fn new(top_left: GeoPoint, bottom_right: GeoPoint) -> Self {
        Self {
            top_left,
            bottom_right,
        }
    }
}

/// Range bound on the number of values an array field holds.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
pub struct ValuesCountCondition {
    pub gt: Option<u64>,
    pub gte: Option<u64>,
    pub lt: Option<u64>,
    pub lte: Option<u64>,
}

impl ValuesCountCondition {
    pub fn new() -> Self {
        Self {
            gt: None,
            gte: None,
            lt: None,
            lte: None,
        }
    }

    pub fn gt(mut self, value: u64) -> Self {
        self.gt = Some(value);
        self
    }

    pub fn gte(mut self, value: u64) -> Self {
        self.gte = Some(value);
        self
    }

    pub fn lt(mut self, value: u64) -> Self {
        self.lt = Some(value);
        self
    }

    pub fn lte(mut self, value: u64) -> Self {
        self.lte = Some(value);
        self
    }
}

impl Default for ValuesCountCondition {
    fn default() -> Self {
        Self::new()
    }
}

/// Top-level payload filter with must/should/must_not clause groups.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
#[schema(no_recursion)]
pub struct VectorFilter {
    pub must: Option<Vec<FilterCondition>>,
    pub must_not: Option<Vec<FilterCondition>>,
    pub should: Option<Vec<FilterCondition>>,
    pub min_should: Option<MinShouldCondition>,
}

impl VectorFilter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Reject range conditions that mix bound kinds. JSON parsing already
    /// enforces this at the boundary; this covers programmatically built
    /// filters so every read path agrees without its own walk. The
    /// evaluator re-checks as a backstop for paths that take bare
    /// filters without query validation.
    pub fn validate_ranges(&self) -> crate::error::Result<()> {
        for conditions in [&self.must, &self.must_not, &self.should]
            .into_iter()
            .flatten()
        {
            for condition in conditions {
                Self::validate_condition(condition)?;
            }
        }
        if let Some(min_should) = &self.min_should {
            for condition in &min_should.conditions {
                Self::validate_condition(condition)?;
            }
        }
        Ok(())
    }

    fn validate_condition(condition: &FilterCondition) -> crate::error::Result<()> {
        match &condition.condition {
            ConditionType::Range(range) => range
                .check_uniform()
                .map_err(VectorSearchError::InvalidConfig),
            ConditionType::Nested { filter } => filter.validate_ranges(),
            ConditionType::Not { condition } => Self::validate_condition(condition),
            _ => Ok(()),
        }
    }

    pub fn must(mut self, condition: FilterCondition) -> Self {
        self.must.get_or_insert_with(Vec::new).push(condition);
        self
    }

    pub fn must_not(mut self, condition: FilterCondition) -> Self {
        self.must_not.get_or_insert_with(Vec::new).push(condition);
        self
    }

    pub fn should(mut self, condition: FilterCondition) -> Self {
        self.should.get_or_insert_with(Vec::new).push(condition);
        self
    }
}

/// `should` clause with an explicit minimum match count.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
#[schema(no_recursion)]
pub struct MinShouldCondition {
    pub conditions: Vec<FilterCondition>,
    pub min_count: usize,
}

/// A single filter condition: field plus its predicate.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
#[schema(no_recursion)]
pub struct FilterCondition {
    pub field: String,
    pub condition: ConditionType,
}

impl FilterCondition {
    pub fn new(field: impl Into<String>, condition: ConditionType) -> Self {
        Self {
            field: field.into(),
            condition,
        }
    }

    pub fn match_value(field: impl Into<String>, value: impl Into<String>) -> Self {
        Self::new(
            field,
            ConditionType::Match {
                value: value.into(),
            },
        )
    }

    pub fn match_any(field: impl Into<String>, values: Vec<PayloadValue>) -> Self {
        Self::new(field, ConditionType::MatchAny { values })
    }

    pub fn range(field: impl Into<String>, range: RangeCondition) -> Self {
        Self::new(field, ConditionType::Range(range))
    }

    pub fn is_empty(field: impl Into<String>) -> Self {
        Self::new(field, ConditionType::IsEmpty)
    }

    pub fn is_null(field: impl Into<String>) -> Self {
        Self::new(field, ConditionType::IsNull)
    }

    pub fn has_id(ids: Vec<PointId>) -> Self {
        Self::new("_id", ConditionType::HasId { ids })
    }

    pub fn geo_radius(field: impl Into<String>, radius: GeoRadius) -> Self {
        Self::new(field, ConditionType::GeoRadius(radius))
    }

    pub fn geo_bounding_box(field: impl Into<String>, bbox: GeoBoundingBox) -> Self {
        Self::new(field, ConditionType::GeoBoundingBox(bbox))
    }

    pub fn values_count(field: impl Into<String>, count: ValuesCountCondition) -> Self {
        Self::new(field, ConditionType::ValuesCount(count))
    }

    pub fn contains(field: impl Into<String>, value: impl Into<String>) -> Self {
        Self::new(
            field,
            ConditionType::Contains {
                value: value.into(),
            },
        )
    }
}

/// Restricted filter value for OpenAPI documentation.
///
/// The JSON wire shape is identical to a plain JSON value. The untagged
/// representation keeps runtime payloads unchanged while letting the schema
/// expose candidate branches instead of an unknown array item.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
#[serde(untagged)]
#[schema(no_recursion)]
pub enum FilterValue {
    Null,
    Bool(bool),
    Integer(i64),
    UInteger(u64),
    Float(f64),
    String(String),
    Array(Vec<FilterValue>),
    Object(std::collections::HashMap<String, FilterValue>),
}

/// Predicate of a [`FilterCondition`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
#[schema(no_recursion)]
pub enum ConditionType {
    /// Match a scalar field value.
    Match {
        value: String,
    },
    /// Match any of the given values (OR semantics).
    MatchAny {
        #[schema(value_type = Vec<FilterValue>)]
        values: Vec<PayloadValue>,
    },
    /// Range over the field value: numbers, datetimes, or uuids.
    Range(RangeCondition),
    IsEmpty,
    IsNull,
    HasId {
        ids: Vec<PointId>,
    },
    Nested {
        filter: Box<VectorFilter>,
    },
    GeoRadius(GeoRadius),
    GeoBoundingBox(GeoBoundingBox),
    ValuesCount(ValuesCountCondition),
    Contains {
        value: String,
    },
    /// String prefix over the field value; arrays match on any string element.
    StartsWith {
        prefix: String,
    },
    /// Negation of one nested condition for OR branches.
    Not {
        condition: Box<FilterCondition>,
    },
}

/// One endpoint of a range: a number, an RFC3339 datetime, or a uuid.
///
/// JSON numbers decode to `Num`; strings decode to `Uuid` when they
/// normalize to canonical uuid form, otherwise to `Datetime` when they
/// parse as a datetime (microsecond-truncated). Anything else is rejected
/// at the boundary so an invalid filter never reaches evaluation.
/// Serialization writes back the canonical form: numbers as JSON
/// numbers, datetimes as RFC3339 strings, uuids as lowercase hyphenated
/// strings.
#[derive(Debug, Clone, PartialEq)]
pub enum RangeBound {
    Num(f64),
    Datetime(i64),
    Uuid(String),
}

impl From<f64> for RangeBound {
    fn from(value: f64) -> Self {
        Self::Num(value)
    }
}

impl RangeBound {
    /// Parse a datetime endpoint, truncating to microseconds.
    pub fn datetime(value: &str) -> crate::error::Result<Self> {
        parse_datetime_micros(value).map(Self::Datetime).ok_or_else(|| {
            crate::error::VectorSearchError::InvalidConfig(format!(
                "range bound '{value}' is not an accepted datetime (RFC3339, e.g. 2014-01-01T00:00:00Z)"
            ))
        })
    }

    /// Parse a uuid endpoint, normalizing to canonical form.
    pub fn uuid(value: &str) -> crate::error::Result<Self> {
        canonical_uuid(value).map(Self::Uuid).ok_or_else(|| {
            crate::error::VectorSearchError::InvalidConfig(format!(
                "range bound '{value}' is not an accepted uuid"
            ))
        })
    }
}

impl serde::Serialize for RangeBound {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            Self::Num(n) => serializer.serialize_f64(*n),
            Self::Datetime(micros) => serializer.serialize_str(&format_datetime_micros(*micros)),
            Self::Uuid(id) => serializer.serialize_str(id),
        }
    }
}

struct BoundVisitor;

impl<'de> serde::de::Visitor<'de> for BoundVisitor {
    type Value = RangeBound;

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("a number or a datetime/uuid string")
    }

    fn visit_i64<E>(self, value: i64) -> std::result::Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(RangeBound::Num(value as f64))
    }

    fn visit_u64<E>(self, value: u64) -> std::result::Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(RangeBound::Num(value as f64))
    }

    fn visit_f64<E>(self, value: f64) -> std::result::Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(RangeBound::Num(value))
    }

    fn visit_str<E>(self, value: &str) -> std::result::Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        if let Some(id) = canonical_uuid(value) {
            return Ok(RangeBound::Uuid(id));
        }
        if let Some(micros) = parse_datetime_micros(value) {
            return Ok(RangeBound::Datetime(micros));
        }
        Err(E::custom(format!(
            "range bound '{value}' is neither a uuid nor an accepted datetime (RFC3339, e.g. 2014-01-01T00:00:00Z)"
        )))
    }
}

impl<'de> serde::Deserialize<'de> for RangeBound {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        // Filters only cross self-describing boundaries (JSON); a binary
        // format would fail here loudly rather than misread a bound.
        deserializer.deserialize_any(BoundVisitor)
    }
}

/// Wire shape of one range endpoint for OpenAPI: a JSON number or string.
/// This mirrors [`RangeBound`] the way [`FilterValue`] mirrors payload
/// values: runtime keeps the typed form, the schema shows the wire shape.
#[derive(utoipa::ToSchema)]
#[allow(dead_code)]
enum RangeBoundSchema {
    Number(f64),
    Text(String),
}

/// Microseconds since the Unix epoch for an accepted datetime string:
/// RFC3339 first, then date-only and naive datetime forms assumed UTC.
/// Truncates below microseconds so index and evaluator compare the same
/// value. Returns `None` for anything unparseable.
pub(crate) fn parse_datetime_micros(s: &str) -> Option<i64> {
    if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(s) {
        return Some(dt.timestamp_micros());
    }
    if let Ok(date) = chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d") {
        let day = date.and_hms_opt(0, 0, 0)?;
        return Some(day.and_utc().timestamp_micros());
    }
    for format in ["%Y-%m-%dT%H:%M:%S%.f", "%Y-%m-%d %H:%M:%S%.f"] {
        if let Ok(naive) = chrono::NaiveDateTime::parse_from_str(s, format) {
            return Some(naive.and_utc().timestamp_micros());
        }
    }
    None
}

/// Canonical RFC3339 rendering of microsecond timestamps for range
/// bounds. Values outside the representable datetime range saturate to
/// the nearer extreme instead of failing.
pub(crate) fn format_datetime_micros(micros: i64) -> String {
    let dt = chrono::DateTime::from_timestamp_micros(micros).unwrap_or_else(|| {
        if micros < 0 {
            chrono::DateTime::<chrono::Utc>::MIN_UTC
        } else {
            chrono::DateTime::<chrono::Utc>::MAX_UTC
        }
    });
    dt.to_rfc3339_opts(chrono::SecondsFormat::AutoSi, true)
}

/// Canonical lowercase hyphenated form of a uuid input. Accepts hyphenated
/// and plain hex, braces, and a `urn:uuid:` prefix; upper case is folded.
/// Returns `None` for anything that is not 32 hex digits.
pub(crate) fn canonical_uuid(s: &str) -> Option<String> {
    let rest = s
        .strip_prefix("urn:uuid:")
        .or_else(|| s.strip_prefix("URN:UUID:"))
        .unwrap_or(s);
    let rest = rest
        .strip_prefix('{')
        .and_then(|inner| inner.strip_suffix('}'))
        .unwrap_or(rest);
    let hex: String = rest.chars().filter(|c| *c != '-').collect();
    if hex.len() != 32 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let hex = hex.to_ascii_lowercase();
    Some(format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    ))
}

/// Range bounds over numbers, datetimes, or uuids. Absent bounds are open.
/// All present bounds must share one kind; mixing numbers with
/// datetime/uuid strings (or datetimes with uuids) is rejected at parse
/// time and fails closed at evaluation.
#[derive(Debug, Clone, serde::Serialize, utoipa::ToSchema)]
pub struct RangeCondition {
    #[schema(value_type = Option<RangeBoundSchema>)]
    pub gt: Option<RangeBound>,
    #[schema(value_type = Option<RangeBoundSchema>)]
    pub gte: Option<RangeBound>,
    #[schema(value_type = Option<RangeBoundSchema>)]
    pub lt: Option<RangeBound>,
    #[schema(value_type = Option<RangeBoundSchema>)]
    pub lte: Option<RangeBound>,
}

impl<'de> serde::Deserialize<'de> for RangeCondition {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct Fields {
            gt: Option<RangeBound>,
            gte: Option<RangeBound>,
            lt: Option<RangeBound>,
            lte: Option<RangeBound>,
        }
        let fields = Fields::deserialize(deserializer)?;
        let condition = Self {
            gt: fields.gt,
            gte: fields.gte,
            lt: fields.lt,
            lte: fields.lte,
        };
        condition
            .check_uniform()
            .map_err(serde::de::Error::custom)?;
        Ok(condition)
    }
}

impl RangeCondition {
    pub fn new() -> Self {
        Self {
            gt: None,
            gte: None,
            lt: None,
            lte: None,
        }
    }

    /// All present bounds share one kind; mixing kinds cannot order
    /// against a single stored value and is rejected.
    fn check_uniform(&self) -> std::result::Result<(), String> {
        let mut kind: Option<u8> = None;
        for bound in [&self.gt, &self.gte, &self.lt, &self.lte]
            .into_iter()
            .flatten()
        {
            let current = match bound {
                RangeBound::Num(_) => 0,
                RangeBound::Datetime(_) => 1,
                RangeBound::Uuid(_) => 2,
            };
            if let Some(previous) = kind {
                if previous != current {
                    return Err(
                        "range bounds mix numeric, datetime and uuid values".to_string()
                    );
                }
            } else {
                kind = Some(current);
            }
        }
        Ok(())
    }

    pub fn gt(mut self, value: f64) -> Self {
        self.gt = Some(RangeBound::Num(value));
        self
    }

    pub fn gte(mut self, value: f64) -> Self {
        self.gte = Some(RangeBound::Num(value));
        self
    }

    pub fn lt(mut self, value: f64) -> Self {
        self.lt = Some(RangeBound::Num(value));
        self
    }

    pub fn lte(mut self, value: f64) -> Self {
        self.lte = Some(RangeBound::Num(value));
        self
    }

    pub fn gt_bound(mut self, bound: RangeBound) -> Self {
        self.gt = Some(bound);
        self
    }

    pub fn gte_bound(mut self, bound: RangeBound) -> Self {
        self.gte = Some(bound);
        self
    }

    pub fn lt_bound(mut self, bound: RangeBound) -> Self {
        self.lt = Some(bound);
        self
    }

    pub fn lte_bound(mut self, bound: RangeBound) -> Self {
        self.lte = Some(bound);
        self
    }
}

impl Default for RangeCondition {
    fn default() -> Self {
        Self::new()
    }
}

/// Returned-payload projection for search results.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize, utoipa::ToSchema)]
pub struct PayloadSelector {
    pub include: Option<Vec<String>>,
    pub exclude: Option<Vec<String>>,
}

impl PayloadSelector {
    /// Apply this selector to a payload map: include-list keeps only the
    /// listed fields, exclude-list removes them.
    pub fn apply(&self, payload: &Payload) -> Payload {
        let mut out = if let Some(include) = &self.include {
            include
                .iter()
                .filter_map(|k| payload.get(k).map(|v| (k.clone(), v.clone())))
                .collect::<Payload>()
        } else {
            payload.clone()
        };
        if let Some(exclude) = &self.exclude {
            for k in exclude {
                out.remove(k);
            }
        }
        out
    }

    pub fn include(fields: Vec<String>) -> Self {
        Self {
            include: Some(fields),
            exclude: None,
        }
    }

    pub fn exclude(fields: Vec<String>) -> Self {
        Self {
            include: None,
            exclude: Some(fields),
        }
    }

    pub fn all() -> Self {
        Self {
            include: None,
            exclude: None,
        }
    }
}
