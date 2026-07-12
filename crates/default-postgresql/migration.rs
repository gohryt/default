//! Transactional, allocator-explicit PostgreSQL schema migrations.

#![allow(clippy::result_large_err)]
// `PostgresError` deliberately keeps bounded server diagnostics inline. Boxing it in the migration
// wrapper would add an ambient allocation to startup failure and rollback paths.

use std::{alloc::Allocator, time::Duration};

use default_system::{Deadline, System};
use sha2::{Digest, Sha384};

use crate::{
    Connection, DecodeError, PostgresError, ToSql, Transaction, TransactionStatus,
    validate_query_message,
};

const SET_READ_COMMITTED: &str = "SET TRANSACTION ISOLATION LEVEL READ COMMITTED";
const SET_STANDARD_STRINGS: &str = "SET LOCAL standard_conforming_strings TO on";
const CURRENT_DATABASE: &str = "SELECT current_database()";
const SET_LOCK_TIMEOUT: &str = r#"
SELECT set_config(
    'lock_timeout',
    CASE
        WHEN setting::bigint = 0 THEN $1::text
        ELSE LEAST(setting::bigint, $1)::text
    END,
    true
)
FROM pg_settings
WHERE name = 'lock_timeout'
"#;
const ENSURE_MIGRATIONS_TABLE: &str = r#"
CREATE TABLE IF NOT EXISTS _sqlx_migrations (
    version BIGINT PRIMARY KEY,
    description TEXT NOT NULL,
    installed_on TIMESTAMPTZ NOT NULL DEFAULT now(),
    success BOOLEAN NOT NULL,
    checksum BYTEA NOT NULL,
    execution_time BIGINT NOT NULL
)
"#;
const LOCK_MIGRATIONS: &str = "SELECT pg_advisory_xact_lock($1)";
const LOCK_CLEANUP_RESERVE: Duration = Duration::from_millis(250);
const READ_APPLIED_MIGRATIONS: &str = r#"
SELECT version, description, success, encode(checksum, 'hex')
FROM _sqlx_migrations
ORDER BY version
"#;
const RECORD_MIGRATION: &str = r#"
INSERT INTO _sqlx_migrations (version, description, success, checksum, execution_time)
VALUES ($1, $2, TRUE, $3, $4)
"#;

/// One embedded, transactional PostgreSQL migration.
///
/// The SQL is borrowed from the program image and is split into individual PostgreSQL statements
/// before any wire I/O. Its SHA-384 checksum is compatible with SQLx's migration history, allowing
/// an application to replace SQLx without replaying already-applied DDL. Execution selects
/// `standard_conforming_strings=on`; use explicit `E'...'` syntax when backslash escapes are
/// intended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use = "a migration must be included in a Migrator plan"]
pub struct Migration {
    version: i64,
    description: &'static str,
    sql: &'static str,
}

impl Migration {
    /// Creates an embedded migration descriptor. When adopting SQLx history, `description` must
    /// exactly match SQLx's filename-derived value (migration suffix removed and `_` replaced by
    /// spaces), because the native runner validates descriptions in addition to checksums.
    pub const fn new(version: i64, description: &'static str, sql: &'static str) -> Self {
        Self {
            version,
            description,
            sql,
        }
    }

    pub const fn version(&self) -> i64 {
        self.version
    }

    pub const fn description(&self) -> &'static str {
        self.description
    }

    pub const fn sql(&self) -> &'static str {
        self.sql
    }

    /// SHA-384 of the exact embedded SQL bytes.
    pub fn checksum(&self) -> [u8; 48] {
        let digest = Sha384::digest(self.sql.as_bytes());
        let mut checksum = [0u8; 48];
        checksum.copy_from_slice(&digest);
        checksum
    }
}

/// Invalid embedded migration SQL.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MigrationSqlError {
    InteriorNul,
    StatementTooLarge,
    UnterminatedSingleQuotedString,
    UnterminatedDoubleQuotedIdentifier,
    UnterminatedDollarQuotedString,
    UnterminatedBlockComment,
    UnterminatedParenthesis,
    UnterminatedAtomicBody,
    UnexpectedClosingParenthesis,
    UnsupportedAtomicCase,
    UnsupportedCopy,
    TransactionControl,
}

impl std::fmt::Display for MigrationSqlError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let message = match self {
            Self::InteriorNul => "SQL contains an interior NUL byte",
            Self::StatementTooLarge => "a SQL statement is too large for PostgreSQL framing",
            Self::UnterminatedSingleQuotedString => "SQL contains an unterminated string literal",
            Self::UnterminatedDoubleQuotedIdentifier => {
                "SQL contains an unterminated quoted identifier"
            }
            Self::UnterminatedDollarQuotedString => {
                "SQL contains an unterminated dollar-quoted string"
            }
            Self::UnterminatedBlockComment => "SQL contains an unterminated block comment",
            Self::UnterminatedParenthesis => "SQL contains an unterminated parenthesized group",
            Self::UnterminatedAtomicBody => {
                "SQL contains an unterminated BEGIN ATOMIC routine body"
            }
            Self::UnexpectedClosingParenthesis => "SQL contains an unexpected closing parenthesis",
            Self::UnsupportedAtomicCase => {
                "BEGIN ATOMIC supports searched CASE WHEN; simple CASE and CASE labels are ambiguous"
            }
            Self::UnsupportedCopy => {
                "COPY statements require a dedicated streaming owner and are not migrations"
            }
            Self::TransactionControl => {
                "migration SQL must not contain explicit transaction-control statements"
            }
        };
        formatter.write_str(message)
    }
}

impl std::error::Error for MigrationSqlError {}

/// A migration plan rejected before any database I/O.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MigrationPlanError {
    NonPositiveVersion {
        index: usize,
        version: i64,
    },
    NonIncreasingVersion {
        index: usize,
        previous: i64,
        current: i64,
    },
    EmptyDescription {
        index: usize,
        version: i64,
    },
    InvalidDescription {
        index: usize,
        version: i64,
    },
    EmptySql {
        index: usize,
        version: i64,
    },
    InvalidSql {
        index: usize,
        version: i64,
        error: MigrationSqlError,
    },
}

impl std::fmt::Display for MigrationPlanError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonPositiveVersion { index, version } => {
                write!(
                    formatter,
                    "migration {index} has non-positive version {version}"
                )
            }
            Self::NonIncreasingVersion {
                index,
                previous,
                current,
            } => write!(
                formatter,
                "migration {index} version {current} does not follow {previous}"
            ),
            Self::EmptyDescription { index, version } => {
                write!(
                    formatter,
                    "migration {index} version {version} has no description"
                )
            }
            Self::InvalidDescription { index, version } => write!(
                formatter,
                "migration {index} version {version} has an invalid description"
            ),
            Self::EmptySql { index, version } => {
                write!(
                    formatter,
                    "migration {index} version {version} contains no statements"
                )
            }
            Self::InvalidSql {
                index,
                version,
                error,
            } => write!(
                formatter,
                "migration {index} version {version} has invalid SQL: {error}"
            ),
        }
    }
}

impl std::error::Error for MigrationPlanError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidSql { error, .. } => Some(error),
            _ => None,
        }
    }
}

/// Difference between the embedded plan and already-applied database history.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MigrationDrift {
    MissingFromPlan,
    DescriptionMismatch,
    ChecksumMismatch,
    Dirty,
    OutOfOrder,
}

impl std::fmt::Display for MigrationDrift {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let message = match self {
            Self::MissingFromPlan => "applied migration is missing from the embedded plan",
            Self::DescriptionMismatch => "applied migration description differs from the plan",
            Self::ChecksumMismatch => "applied migration checksum differs from the plan",
            Self::Dirty => "migration history contains an unsuccessful migration",
            Self::OutOfOrder => {
                "an earlier plan migration is missing while a later migration is applied"
            }
        };
        formatter.write_str(message)
    }
}

impl std::error::Error for MigrationDrift {}

/// Migration setup, history, decoding, or PostgreSQL failure.
#[derive(Debug)]
#[non_exhaustive]
pub enum MigrationError {
    Plan(MigrationPlanError),
    Allocation,
    Decode(DecodeError),
    Drift { version: i64, kind: MigrationDrift },
    Apply { version: i64, source: PostgresError },
    TransactionEscaped { version: i64 },
    Postgres(PostgresError),
}

impl std::fmt::Display for MigrationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Plan(error) => error.fmt(formatter),
            Self::Allocation => formatter.write_str("could not allocate migration scratch state"),
            Self::Decode(error) => write!(formatter, "invalid migration history row: {error}"),
            Self::Drift { version, kind } => {
                write!(
                    formatter,
                    "migration history drift at version {version}: {kind}"
                )
            }
            Self::Apply { version, source } => {
                write!(formatter, "migration {version} failed: {source}")
            }
            Self::TransactionEscaped { version } => write!(
                formatter,
                "migration {version} escaped the runner-owned transaction"
            ),
            Self::Postgres(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for MigrationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Plan(error) => Some(error),
            Self::Decode(error) => Some(error),
            Self::Drift { kind, .. } => Some(kind),
            Self::Apply { source, .. } => Some(source),
            Self::Postgres(error) => Some(error),
            _ => None,
        }
    }
}

impl From<PostgresError> for MigrationError {
    fn from(error: PostgresError) -> Self {
        Self::Postgres(error)
    }
}

impl From<DecodeError> for MigrationError {
    fn from(error: DecodeError) -> Self {
        Self::Decode(error)
    }
}

/// Counts migrations observed and newly committed by one run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[must_use = "migration results should be checked or logged"]
pub struct MigrationReport {
    already_applied: usize,
    applied: usize,
}

impl MigrationReport {
    pub const fn already_applied(self) -> usize {
        self.already_applied
    }

    pub const fn applied(self) -> usize {
        self.applied
    }
}

#[derive(Clone, Copy)]
struct PreparedMigration {
    checksum: [u8; 48],
    applied: bool,
}

/// A borrowed, ordered migration plan.
#[derive(Clone, Copy, Debug)]
#[must_use = "a migrator does nothing until run_in is called"]
pub struct Migrator<'plan> {
    migrations: &'plan [Migration],
    additional_lock_key: Option<i64>,
}

impl<'plan> Migrator<'plan> {
    pub const fn new(migrations: &'plan [Migration]) -> Self {
        Self {
            migrations,
            additional_lock_key: None,
        }
    }

    /// Adds an application-specific database-local lock after the mandatory SQLx-compatible lock.
    pub const fn with_additional_lock_key(mut self, lock_key: i64) -> Self {
        self.additional_lock_key = Some(lock_key);
        self
    }

    pub const fn migrations(&self) -> &'plan [Migration] {
        self.migrations
    }

    pub const fn additional_lock_key(&self) -> Option<i64> {
        self.additional_lock_key
    }

    /// Validates ordering, descriptions, framing, SQL lexical boundaries, and transaction
    /// ownership without allocating or performing I/O.
    pub fn validate(&self) -> std::result::Result<(), MigrationPlanError> {
        let mut previous = None;
        for (index, migration) in self.migrations.iter().enumerate() {
            if migration.version <= 0 {
                return Err(MigrationPlanError::NonPositiveVersion {
                    index,
                    version: migration.version,
                });
            }
            if let Some(previous) = previous
                && migration.version <= previous
            {
                return Err(MigrationPlanError::NonIncreasingVersion {
                    index,
                    previous,
                    current: migration.version,
                });
            }
            previous = Some(migration.version);

            if migration.description.trim().is_empty() {
                return Err(MigrationPlanError::EmptyDescription {
                    index,
                    version: migration.version,
                });
            }
            if migration.description.as_bytes().contains(&0) {
                return Err(MigrationPlanError::InvalidDescription {
                    index,
                    version: migration.version,
                });
            }

            let mut statement_count = 0usize;
            for statement in Statements::new(migration.sql) {
                let statement = statement.map_err(|error| MigrationPlanError::InvalidSql {
                    index,
                    version: migration.version,
                    error,
                })?;
                if forbidden_transaction_statement(statement) {
                    return Err(MigrationPlanError::InvalidSql {
                        index,
                        version: migration.version,
                        error: MigrationSqlError::TransactionControl,
                    });
                }
                if first_keyword(statement)
                    .is_some_and(|keyword| keyword.eq_ignore_ascii_case("COPY"))
                {
                    return Err(MigrationPlanError::InvalidSql {
                        index,
                        version: migration.version,
                        error: MigrationSqlError::UnsupportedCopy,
                    });
                }
                validate_query_message(statement).map_err(|error| {
                    MigrationPlanError::InvalidSql {
                        index,
                        version: migration.version,
                        error: if error.kind() == std::io::ErrorKind::InvalidInput {
                            MigrationSqlError::InteriorNul
                        } else {
                            MigrationSqlError::StatementTooLarge
                        },
                    }
                })?;
                statement_count += 1;
            }
            if statement_count == 0 {
                return Err(MigrationPlanError::EmptySql {
                    index,
                    version: migration.version,
                });
            }
        }
        Ok(())
    }

    /// Applies every pending migration under one advisory-locked transaction and one absolute
    /// deadline. `scratch_allocator` owns the prepared checksum/applied-state vector and bounded
    /// internal command results; lending history and migration rows use the connection allocator.
    /// Plan validation and prepared-state allocation finish before `BEGIN` reaches the wire.
    /// Every migration statement is parsed with transaction-local
    /// `standard_conforming_strings=on`, matching the splitter's deterministic quote rules.
    pub fn run_in<A, A2>(
        &self,
        system: &dyn System,
        connection: &mut Connection<A>,
        deadline: Deadline,
        scratch_allocator: A2,
    ) -> std::result::Result<MigrationReport, MigrationError>
    where
        A: Allocator + Clone,
        A2: Allocator + Clone,
    {
        self.validate().map_err(MigrationError::Plan)?;

        let mut prepared = Vec::new_in(scratch_allocator.clone());
        prepared
            .try_reserve_exact(self.migrations.len())
            .map_err(|_| MigrationError::Allocation)?;
        for migration in self.migrations {
            prepared.push(PreparedMigration {
                checksum: migration.checksum(),
                applied: false,
            });
        }

        let mut transaction = connection.transaction(system, deadline)?;
        let result = self.run_transaction(
            system,
            &mut transaction,
            deadline,
            &mut prepared,
            scratch_allocator,
        );
        match result {
            Ok(report) => {
                let commit = transaction.commit(system);
                match commit {
                    Ok(()) => Ok(report),
                    Err(error) => {
                        if !connection.is_reusable() {
                            connection.close_poisoned();
                        }
                        Err(MigrationError::Postgres(error))
                    }
                }
            }
            Err(error) => {
                // A server error normally leaves the transaction at Ready(E), where rollback
                // restores the connection. A timeout/protocol failure may already have poisoned
                // it; rollback then fails locally and the original migration error remains primary.
                drop(transaction.rollback(system));
                if !connection.is_reusable() {
                    // A server-side lock_timeout normally leaves cleanup reserve for ROLLBACK.
                    // If transport progress consumes that reserve, closing the socket is the
                    // fail-closed fallback: PostgreSQL aborts when it observes the disconnect.
                    connection.close_poisoned();
                }
                Err(error)
            }
        }
    }

    fn run_transaction<A, A2>(
        &self,
        system: &dyn System,
        transaction: &mut Transaction<'_, A>,
        deadline: Deadline,
        prepared: &mut [PreparedMigration],
        scratch_allocator: A2,
    ) -> std::result::Result<MigrationReport, MigrationError>
    where
        A: Allocator + Clone,
        A2: Allocator + Clone,
    {
        drop(transaction.execute_params_in(system, SET_READ_COMMITTED, &[], scratch_allocator.clone())?);
        drop(transaction.execute_params_in(system, 
            SET_STANDARD_STRINGS,
            &[],
            scratch_allocator.clone(),
        )?);

        let sqlx_lock_key = {
            let database =
                transaction.execute_params_in(system, CURRENT_DATABASE, &[], scratch_allocator.clone())?;
            let row = database.rows().first().ok_or(PostgresError::Protocol(
                "current_database() returned no row".into(),
            ))?;
            sqlx_compatible_lock_key(row.get::<&str>(0)?)
        };
        acquire_migration_lock(
            system,
            transaction,
            deadline,
            sqlx_lock_key,
            scratch_allocator.clone(),
        )?;
        if let Some(additional_lock_key) = self.additional_lock_key
            && additional_lock_key != sqlx_lock_key
        {
            acquire_migration_lock(
                system,
                transaction,
                deadline,
                additional_lock_key,
                scratch_allocator.clone(),
            )?;
        }
        configure_lock_timeout(system, transaction, deadline, scratch_allocator.clone())?;
        drop(transaction.execute_params_in(system, 
            ENSURE_MIGRATIONS_TABLE,
            &[],
            scratch_allocator.clone(),
        )?);

        let mut history_error = None;
        {
            configure_lock_timeout(system, transaction, deadline, scratch_allocator.clone())?;
            let mut stream = transaction.query_stream(system, READ_APPLIED_MIGRATIONS)?;
            while let Some(row) = stream.next_row(system)? {
                let decoded: std::result::Result<(i64, &str, bool, &str), DecodeError> =
                    (|| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)))();
                let (version, description, success, checksum) = match decoded {
                    Ok(decoded) => decoded,
                    Err(error) => {
                        history_error.get_or_insert(MigrationError::Decode(error));
                        continue;
                    }
                };
                let index = match self
                    .migrations
                    .binary_search_by_key(&version, Migration::version)
                {
                    Ok(index) => index,
                    Err(_) => {
                        history_error.get_or_insert(MigrationError::Drift {
                            version,
                            kind: MigrationDrift::MissingFromPlan,
                        });
                        continue;
                    }
                };
                if !success {
                    history_error.get_or_insert(MigrationError::Drift {
                        version,
                        kind: MigrationDrift::Dirty,
                    });
                    continue;
                }
                if description != self.migrations[index].description {
                    history_error.get_or_insert(MigrationError::Drift {
                        version,
                        kind: MigrationDrift::DescriptionMismatch,
                    });
                    continue;
                }
                let checksum_hex = hex_checksum(&prepared[index].checksum);
                let expected = std::str::from_utf8(&checksum_hex)
                    .expect("hexadecimal migration checksum is valid UTF-8");
                if checksum != expected {
                    history_error.get_or_insert(MigrationError::Drift {
                        version,
                        kind: MigrationDrift::ChecksumMismatch,
                    });
                    continue;
                }
                prepared[index].applied = true;
            }
        }
        if let Some(error) = history_error {
            return Err(error);
        }
        if let Some(index) = first_out_of_order(prepared) {
            return Err(MigrationError::Drift {
                version: self.migrations[index].version,
                kind: MigrationDrift::OutOfOrder,
            });
        }

        let already_applied = prepared
            .iter()
            .filter(|migration| migration.applied)
            .count();
        let mut applied = 0usize;
        for (index, (migration, prepared)) in
            self.migrations.iter().zip(prepared.iter_mut()).enumerate()
        {
            if prepared.applied {
                continue;
            }
            let started = system.now();
            for statement in Statements::new(migration.sql) {
                let statement = statement.map_err(|error| {
                    MigrationError::Plan(MigrationPlanError::InvalidSql {
                        index,
                        version: migration.version,
                        error,
                    })
                })?;
                drop(
                    transaction
                        .execute_params_in(
                            system,
                            SET_STANDARD_STRINGS,
                            &[],
                            scratch_allocator.clone(),
                        )
                        .map_err(|source| MigrationError::Apply {
                            version: migration.version,
                            source,
                        })?,
                );
                configure_lock_timeout(system, transaction, deadline, scratch_allocator.clone())
                    .map_err(|source| MigrationError::Apply {
                        version: migration.version,
                        source,
                    })?;
                // Extended Parse accepts one SQL-standard BEGIN ATOMIC/rule statement with
                // internal semicolons, but rejects an accidentally under-split top-level command
                // sequence before executing its first command. This is defense in depth for the
                // lexical transaction-control validation above.
                let mut rows = transaction
                    .query_params_stream(system, statement, &[])
                    .map_err(|source| MigrationError::Apply {
                        version: migration.version,
                        source,
                    })?;
                while rows
                    .next_row(system)
                    .map_err(|source| MigrationError::Apply {
                        version: migration.version,
                        source,
                    })?
                    .is_some()
                {}
                drop(rows);
                if transaction.status() != Some(TransactionStatus::InTransaction) {
                    return Err(MigrationError::TransactionEscaped {
                        version: migration.version,
                    });
                }
            }

            let elapsed = system.now().duration_since(started);
            let execution_time = i64::try_from(elapsed.as_nanos()).unwrap_or(i64::MAX);
            let checksum: &[u8] = &prepared.checksum;
            let description = migration.description;
            configure_lock_timeout(system, transaction, deadline, scratch_allocator.clone())
                .map_err(|source| MigrationError::Apply {
                    version: migration.version,
                    source,
                })?;
            drop(
                transaction
                    .execute_params_in(
                        system,
                        RECORD_MIGRATION,
                        &[
                            &migration.version as &dyn ToSql,
                            &description,
                            &checksum,
                            &execution_time,
                        ],
                        scratch_allocator.clone(),
                    )
                    .map_err(|source| MigrationError::Apply {
                        version: migration.version,
                        source,
                    })?,
            );
            if transaction.status() != Some(TransactionStatus::InTransaction) {
                return Err(MigrationError::TransactionEscaped {
                    version: migration.version,
                });
            }
            prepared.applied = true;
            applied += 1;
        }

        configure_lock_timeout(system, transaction, deadline, scratch_allocator)?;

        Ok(MigrationReport {
            already_applied,
            applied,
        })
    }
}

fn sqlx_compatible_lock_key(database_name: &str) -> i64 {
    const CRC_IEEE: crc::Crc<u32> = crc::Crc::<u32>::new(&crc::CRC_32_ISO_HDLC);
    const SQLX_MAGIC: i64 = 0x3d32_ad9e;
    SQLX_MAGIC * i64::from(CRC_IEEE.checksum(database_name.as_bytes()))
}

fn acquire_migration_lock<A, A2>(
    system: &dyn System,
    transaction: &mut Transaction<'_, A>,
    deadline: Deadline,
    lock_key: i64,
    scratch_allocator: A2,
) -> std::result::Result<(), PostgresError>
where
    A: Allocator + Clone,
    A2: Allocator + Clone,
{
    configure_lock_timeout(system, transaction, deadline, scratch_allocator.clone())?;
    drop(transaction.execute_params_in(system, LOCK_MIGRATIONS, &[&lock_key], scratch_allocator)?);
    Ok(())
}

fn configure_lock_timeout<A, A2>(
    system: &dyn System,
    transaction: &mut Transaction<'_, A>,
    deadline: Deadline,
    scratch_allocator: A2,
) -> std::result::Result<(), PostgresError>
where
    A: Allocator + Clone,
    A2: Allocator + Clone,
{
    let Some(remaining) = deadline.remaining(system.now()) else {
        // An unbounded caller preserves any stricter role/database policy.
        return Ok(());
    };
    if remaining <= LOCK_CLEANUP_RESERVE {
        return Err(PostgresError::Timeout(crate::TimeoutPhase::Query));
    }
    let timeout_millis = i64::try_from(
        (remaining - LOCK_CLEANUP_RESERVE)
            .as_millis()
            .min(i32::MAX as u128),
    )
    .expect("lock_timeout clamp fits i64")
    .max(1);
    drop(transaction.execute_params_in(system, SET_LOCK_TIMEOUT, &[&timeout_millis], scratch_allocator)?);
    Ok(())
}

fn first_out_of_order(prepared: &[PreparedMigration]) -> Option<usize> {
    let mut first_pending = None;
    for (index, migration) in prepared.iter().enumerate() {
        if migration.applied {
            if let Some(first_pending) = first_pending {
                return Some(first_pending);
            }
        } else if first_pending.is_none() {
            first_pending = Some(index);
        }
    }
    None
}

fn hex_checksum(checksum: &[u8; 48]) -> [u8; 96] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = [0u8; 96];
    for (index, byte) in checksum.iter().copied().enumerate() {
        output[index * 2] = HEX[usize::from(byte >> 4)];
        output[index * 2 + 1] = HEX[usize::from(byte & 0x0f)];
    }
    output
}

fn forbidden_transaction_statement(statement: &str) -> bool {
    first_keyword(statement).is_some_and(|keyword| {
        [
            "ABORT",
            "BEGIN",
            "COMMIT",
            "END",
            "PREPARE",
            "RELEASE",
            "ROLLBACK",
            "SAVEPOINT",
            "START",
        ]
        .iter()
        .any(|candidate| keyword.eq_ignore_ascii_case(candidate))
    })
}

fn first_keyword(statement: &str) -> Option<&str> {
    let bytes = statement.as_bytes();
    let mut cursor = 0usize;
    loop {
        while bytes.get(cursor).is_some_and(u8::is_ascii_whitespace) {
            cursor += 1;
        }
        if bytes.get(cursor..cursor + 2) == Some(b"--") {
            cursor += 2;
            while bytes
                .get(cursor)
                .is_some_and(|byte| !matches!(*byte, b'\n' | b'\r'))
            {
                cursor += 1;
            }
            continue;
        }
        if bytes.get(cursor..cursor + 2) == Some(b"/*") {
            cursor += 2;
            let mut depth = 1usize;
            while cursor < bytes.len() && depth != 0 {
                if bytes.get(cursor..cursor + 2) == Some(b"/*") {
                    depth += 1;
                    cursor += 2;
                } else if bytes.get(cursor..cursor + 2) == Some(b"*/") {
                    depth -= 1;
                    cursor += 2;
                } else {
                    cursor += 1;
                }
            }
            continue;
        }
        break;
    }
    let start = cursor;
    while bytes
        .get(cursor)
        .is_some_and(|byte| byte.is_ascii_alphabetic())
    {
        cursor += 1;
    }
    (cursor != start).then(|| &statement[start..cursor])
}

#[derive(Clone, Copy)]
enum SqlState<'sql> {
    Normal,
    SingleQuoted { backslash_escapes: bool },
    DoubleQuoted,
    DollarQuoted(&'sql [u8]),
    LineComment,
    BlockComment(usize),
}

struct Statements<'sql> {
    sql: &'sql str,
    cursor: usize,
    finished: bool,
}

impl<'sql> Statements<'sql> {
    const fn new(sql: &'sql str) -> Self {
        Self {
            sql,
            cursor: 0,
            finished: false,
        }
    }
}

impl<'sql> Iterator for Statements<'sql> {
    type Item = std::result::Result<&'sql str, MigrationSqlError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        let bytes = self.sql.as_bytes();
        if self.cursor == 0 && bytes.contains(&0) {
            self.finished = true;
            return Some(Err(MigrationSqlError::InteriorNul));
        }

        loop {
            let start = self.cursor;
            let mut cursor = start;
            let mut state = SqlState::Normal;
            let mut has_token = false;
            let mut parenthesis_depth = 0usize;
            let routine_definition = starts_routine_definition(bytes, start);
            let mut atomic_body = false;
            let mut case_depth = 0usize;
            while cursor < bytes.len() {
                match state {
                    SqlState::Normal => match bytes[cursor] {
                        _ if parenthesis_depth == 0
                            && routine_definition
                            && !atomic_body
                            && begins_atomic_body(bytes, cursor) =>
                        {
                            atomic_body = true;
                            has_token = true;
                            cursor += 1;
                        }
                        _ if atomic_body && ascii_keyword_end(bytes, cursor, b"CASE").is_some() => {
                            if !begins_searched_case(bytes, cursor) {
                                self.finished = true;
                                return Some(Err(MigrationSqlError::UnsupportedAtomicCase));
                            }
                            case_depth += 1;
                            has_token = true;
                            cursor += 1;
                        }
                        _ if atomic_body && ascii_keyword_end(bytes, cursor, b"END").is_some() => {
                            let end = cursor + 3;
                            if case_depth != 0 {
                                case_depth -= 1;
                            } else if atomic_end_is_terminal(bytes, end) {
                                atomic_body = false;
                            }
                            has_token = true;
                            cursor += 1;
                        }
                        b'-' if bytes.get(cursor + 1) == Some(&b'-') => {
                            state = SqlState::LineComment;
                            cursor += 2;
                        }
                        b'/' if bytes.get(cursor + 1) == Some(&b'*') => {
                            state = SqlState::BlockComment(1);
                            cursor += 2;
                        }
                        b'\'' => {
                            has_token = true;
                            state = SqlState::SingleQuoted {
                                backslash_escapes: quote_uses_backslash(bytes, cursor),
                            };
                            cursor += 1;
                        }
                        b'"' => {
                            has_token = true;
                            state = SqlState::DoubleQuoted;
                            cursor += 1;
                        }
                        b'$' => {
                            has_token = true;
                            if let Some(end) = dollar_delimiter(bytes, cursor) {
                                state = SqlState::DollarQuoted(&bytes[cursor..end]);
                                cursor = end;
                            } else {
                                cursor += 1;
                            }
                        }
                        b'(' => {
                            has_token = true;
                            parenthesis_depth += 1;
                            cursor += 1;
                        }
                        b')' => {
                            if parenthesis_depth == 0 {
                                self.finished = true;
                                return Some(Err(MigrationSqlError::UnexpectedClosingParenthesis));
                            }
                            has_token = true;
                            parenthesis_depth -= 1;
                            cursor += 1;
                        }
                        b';' if parenthesis_depth == 0 && !atomic_body => {
                            self.cursor = cursor + 1;
                            if has_token {
                                return Some(Ok(trim_sql_whitespace(&self.sql[start..cursor])));
                            }
                            break;
                        }
                        byte if byte.is_ascii_whitespace() => cursor += 1,
                        _ => {
                            has_token = true;
                            cursor += 1;
                        }
                    },
                    SqlState::SingleQuoted { backslash_escapes } => match bytes[cursor] {
                        b'\\' if backslash_escapes && cursor + 1 < bytes.len() => cursor += 2,
                        b'\'' if bytes.get(cursor + 1) == Some(&b'\'') => cursor += 2,
                        b'\'' => {
                            cursor += 1;
                            if let Some(continuation) = continued_single_quote(bytes, cursor) {
                                cursor = continuation;
                            } else {
                                state = SqlState::Normal;
                            }
                        }
                        _ => cursor += 1,
                    },
                    SqlState::DoubleQuoted => match bytes[cursor] {
                        b'"' if bytes.get(cursor + 1) == Some(&b'"') => cursor += 2,
                        b'"' => {
                            state = SqlState::Normal;
                            cursor += 1;
                        }
                        _ => cursor += 1,
                    },
                    SqlState::DollarQuoted(delimiter) => {
                        if bytes[cursor..].starts_with(delimiter) {
                            cursor += delimiter.len();
                            state = SqlState::Normal;
                        } else {
                            cursor += 1;
                        }
                    }
                    SqlState::LineComment => {
                        if matches!(bytes[cursor], b'\n' | b'\r') {
                            state = SqlState::Normal;
                        }
                        cursor += 1;
                    }
                    SqlState::BlockComment(depth) => {
                        if bytes.get(cursor..cursor + 2) == Some(b"/*") {
                            state = SqlState::BlockComment(depth + 1);
                            cursor += 2;
                        } else if bytes.get(cursor..cursor + 2) == Some(b"*/") {
                            cursor += 2;
                            state = if depth == 1 {
                                SqlState::Normal
                            } else {
                                SqlState::BlockComment(depth - 1)
                            };
                        } else {
                            cursor += 1;
                        }
                    }
                }
            }

            if self.cursor > start {
                continue;
            }
            self.cursor = bytes.len();
            self.finished = true;
            let error = match state {
                SqlState::SingleQuoted { .. } => {
                    Some(MigrationSqlError::UnterminatedSingleQuotedString)
                }
                SqlState::DoubleQuoted => {
                    Some(MigrationSqlError::UnterminatedDoubleQuotedIdentifier)
                }
                SqlState::DollarQuoted(_) => {
                    Some(MigrationSqlError::UnterminatedDollarQuotedString)
                }
                SqlState::BlockComment(_) => Some(MigrationSqlError::UnterminatedBlockComment),
                SqlState::Normal | SqlState::LineComment if atomic_body => {
                    Some(MigrationSqlError::UnterminatedAtomicBody)
                }
                SqlState::Normal | SqlState::LineComment if parenthesis_depth != 0 => {
                    Some(MigrationSqlError::UnterminatedParenthesis)
                }
                SqlState::Normal | SqlState::LineComment => None,
            };
            if let Some(error) = error {
                return Some(Err(error));
            }
            return has_token.then(|| Ok(trim_sql_whitespace(&self.sql[start..])));
        }
    }
}

fn dollar_delimiter(bytes: &[u8], start: usize) -> Option<usize> {
    debug_assert_eq!(bytes[start], b'$');
    if start != 0 && is_identifier_byte(bytes[start - 1]) {
        return None;
    }
    let first = *bytes.get(start + 1)?;
    if first == b'$' {
        return Some(start + 2);
    }
    if !(first.is_ascii_alphabetic() || first == b'_' || !first.is_ascii()) {
        return None;
    }
    let mut cursor = start + 2;
    while bytes
        .get(cursor)
        .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_' || !byte.is_ascii())
    {
        cursor += 1;
    }
    (bytes.get(cursor) == Some(&b'$')).then_some(cursor + 1)
}

fn is_identifier_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'$') || !byte.is_ascii()
}

fn ascii_keyword_end(bytes: &[u8], start: usize, keyword: &[u8]) -> Option<usize> {
    if start != 0 && is_identifier_byte(bytes[start - 1]) {
        return None;
    }
    let end = start.checked_add(keyword.len())?;
    let candidate = bytes.get(start..end)?;
    if !candidate.eq_ignore_ascii_case(keyword)
        || bytes.get(end).is_some_and(|byte| is_identifier_byte(*byte))
    {
        return None;
    }
    Some(end)
}

fn skip_sql_trivia(bytes: &[u8], mut cursor: usize) -> Option<usize> {
    loop {
        while bytes.get(cursor).is_some_and(u8::is_ascii_whitespace) {
            cursor += 1;
        }
        if bytes.get(cursor..cursor + 2) == Some(b"--") {
            cursor += 2;
            while bytes
                .get(cursor)
                .is_some_and(|byte| !matches!(*byte, b'\n' | b'\r'))
            {
                cursor += 1;
            }
            continue;
        }
        if bytes.get(cursor..cursor + 2) == Some(b"/*") {
            cursor += 2;
            let mut depth = 1usize;
            while cursor < bytes.len() && depth != 0 {
                if bytes.get(cursor..cursor + 2) == Some(b"/*") {
                    depth += 1;
                    cursor += 2;
                } else if bytes.get(cursor..cursor + 2) == Some(b"*/") {
                    depth -= 1;
                    cursor += 2;
                } else {
                    cursor += 1;
                }
            }
            if depth != 0 {
                return None;
            }
            continue;
        }
        return Some(cursor);
    }
}

fn next_keyword<'sql>(bytes: &'sql [u8], cursor: &mut usize) -> Option<&'sql [u8]> {
    *cursor = skip_sql_trivia(bytes, *cursor)?;
    let start = *cursor;
    while bytes
        .get(*cursor)
        .is_some_and(|byte| byte.is_ascii_alphabetic())
    {
        *cursor += 1;
    }
    (*cursor != start).then(|| &bytes[start..*cursor])
}

fn starts_routine_definition(bytes: &[u8], start: usize) -> bool {
    let mut cursor = start;
    if !next_keyword(bytes, &mut cursor).is_some_and(|word| word.eq_ignore_ascii_case(b"CREATE")) {
        return false;
    }
    let Some(mut kind) = next_keyword(bytes, &mut cursor) else {
        return false;
    };
    if kind.eq_ignore_ascii_case(b"OR") {
        if !next_keyword(bytes, &mut cursor)
            .is_some_and(|word| word.eq_ignore_ascii_case(b"REPLACE"))
        {
            return false;
        }
        let Some(next) = next_keyword(bytes, &mut cursor) else {
            return false;
        };
        kind = next;
    }
    kind.eq_ignore_ascii_case(b"FUNCTION") || kind.eq_ignore_ascii_case(b"PROCEDURE")
}

fn begins_atomic_body(bytes: &[u8], start: usize) -> bool {
    let Some(after_begin) = ascii_keyword_end(bytes, start, b"BEGIN") else {
        return false;
    };
    let Some(atomic) = skip_sql_trivia(bytes, after_begin) else {
        return false;
    };
    ascii_keyword_end(bytes, atomic, b"ATOMIC").is_some()
}

fn begins_searched_case(bytes: &[u8], start: usize) -> bool {
    let Some(after_case) = ascii_keyword_end(bytes, start, b"CASE") else {
        return false;
    };
    let Some(when) = skip_sql_trivia(bytes, after_case) else {
        return false;
    };
    ascii_keyword_end(bytes, when, b"WHEN").is_some()
}

fn atomic_end_is_terminal(bytes: &[u8], end: usize) -> bool {
    skip_sql_trivia(bytes, end)
        .is_some_and(|cursor| cursor == bytes.len() || bytes.get(cursor) == Some(&b';'))
}

fn continued_single_quote(bytes: &[u8], mut cursor: usize) -> Option<usize> {
    let mut saw_newline = false;
    loop {
        while let Some(byte) = bytes.get(cursor)
            && byte.is_ascii_whitespace()
        {
            saw_newline |= matches!(*byte, b'\n' | b'\r');
            cursor += 1;
        }
        if bytes.get(cursor..cursor + 2) == Some(b"--") {
            cursor += 2;
            while bytes
                .get(cursor)
                .is_some_and(|byte| !matches!(*byte, b'\n' | b'\r'))
            {
                cursor += 1;
            }
            continue;
        }
        break;
    }
    (saw_newline && bytes.get(cursor) == Some(&b'\'')).then_some(cursor + 1)
}

fn trim_sql_whitespace(sql: &str) -> &str {
    sql.trim_matches(|character: char| character.is_ascii_whitespace())
}

fn quote_uses_backslash(bytes: &[u8], quote: usize) -> bool {
    quote >= 1
        && matches!(bytes[quote - 1], b'e' | b'E')
        && (quote == 1 || !is_identifier_byte(bytes[quote - 2]))
}

#[cfg(test)]
#[path = "migration_test.rs"]
mod migration_test;
