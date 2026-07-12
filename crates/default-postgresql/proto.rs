use std::alloc::Allocator;

use default_contract::String;

use crate::{PostgresError, ProtocolError, ServerError, TransactionStatus};

#[derive(Debug)]
pub struct Column<A: Allocator + Clone> {
    pub(crate) name: String<A>,
    pub(crate) type_oid: i32,
    pub(crate) format: i16,
}

impl<A: Allocator + Clone> Column<A> {
    /// Column name reported by PostgreSQL.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// PostgreSQL type OID for this column.
    pub fn type_oid(&self) -> i32 {
        self.type_oid
    }

    /// PostgreSQL format code (`0` for text, `1` for binary).
    pub fn format_code(&self) -> i16 {
        self.format
    }
}

#[derive(Debug)]
#[non_exhaustive]
pub(crate) enum BackendMessage<'a> {
    AuthenticationOk,
    AuthenticationCleartextPassword,
    AuthenticationSASL { payload: &'a [u8] },
    AuthenticationSASLContinue { data: &'a [u8] },
    AuthenticationSASLFinal { data: &'a [u8] },
    RowDescription { payload: &'a [u8] },
    DataRow { payload: &'a [u8] },
    CommandComplete(&'a str),
    CopyInResponse,
    CopyOutResponse,
    CopyData(&'a [u8]),
    CopyDone,
    ReadyForQuery(TransactionStatus),
    ErrorResponse(&'a [u8]),
    NoticeResponse,
    NotificationResponse,
    ParameterStatus,
    BackendKeyData,
    ParseComplete,
    BindComplete,
    NoData,
}

pub(crate) fn parse_backend_message<'a>(
    tag: u8,
    payload: &'a [u8],
) -> Result<BackendMessage<'a>, PostgresError> {
    match tag {
        b'R' => {
            if payload.len() < 4 {
                return Err(PostgresError::Protocol(
                    "invalid AuthenticationRequest payload length".into(),
                ));
            }
            let auth_type = i32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
            match auth_type {
                0 => Ok(BackendMessage::AuthenticationOk),
                3 => Ok(BackendMessage::AuthenticationCleartextPassword),
                10 => Ok(BackendMessage::AuthenticationSASL {
                    payload: &payload[4..],
                }),
                11 => Ok(BackendMessage::AuthenticationSASLContinue {
                    data: &payload[4..],
                }),
                12 => Ok(BackendMessage::AuthenticationSASLFinal {
                    data: &payload[4..],
                }),
                _ => Err(PostgresError::Protocol(
                    ProtocolError::UnsupportedAuthentication(auth_type),
                )),
            }
        }
        b'T' => Ok(BackendMessage::RowDescription { payload }),
        b'D' => Ok(BackendMessage::DataRow { payload }),
        b'C' => {
            let len = payload
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(payload.len());
            let tag_str = std::str::from_utf8(&payload[..len])
                .map_err(|_| PostgresError::Protocol("invalid CommandComplete tag UTF-8".into()))?;
            Ok(BackendMessage::CommandComplete(tag_str))
        }
        b'G' => Ok(BackendMessage::CopyInResponse),
        b'H' => Ok(BackendMessage::CopyOutResponse),
        b'd' => Ok(BackendMessage::CopyData(payload)),
        b'c' => Ok(BackendMessage::CopyDone),
        b'Z' => {
            let [status] = payload else {
                return Err(PostgresError::Protocol(
                    "ReadyForQuery must carry exactly one transaction-status byte".into(),
                ));
            };
            Ok(BackendMessage::ReadyForQuery(
                TransactionStatus::parse(*status).map_err(PostgresError::Protocol)?,
            ))
        }
        b'E' => Ok(BackendMessage::ErrorResponse(payload)),
        b'N' => Ok(BackendMessage::NoticeResponse),
        b'A' => {
            if payload.len() < 7 {
                return Err(PostgresError::Protocol(
                    "invalid NotificationResponse length".into(),
                ));
            }
            let process_id = i32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
            let fields = &payload[4..];
            let channel_end =
                fields
                    .iter()
                    .position(|byte| *byte == 0)
                    .ok_or(PostgresError::Protocol(
                        "NotificationResponse channel is not terminated".into(),
                    ))?;
            let payload_start = channel_end + 1;
            let notification_end = fields[payload_start..]
                .iter()
                .position(|byte| *byte == 0)
                .ok_or(PostgresError::Protocol(
                    "NotificationResponse payload is not terminated".into(),
                ))?
                + payload_start;
            if notification_end + 1 != fields.len() {
                return Err(PostgresError::Protocol(
                    "NotificationResponse contains trailing bytes".into(),
                ));
            }
            std::str::from_utf8(&fields[..channel_end]).map_err(|_| {
                PostgresError::Protocol("invalid NotificationResponse channel UTF-8".into())
            })?;
            std::str::from_utf8(&fields[payload_start..notification_end]).map_err(|_| {
                PostgresError::Protocol("invalid NotificationResponse payload UTF-8".into())
            })?;
            let _ = process_id;
            Ok(BackendMessage::NotificationResponse)
        }
        b'S' => {
            let name_end = payload
                .iter()
                .position(|&b| b == 0)
                .ok_or(PostgresError::Protocol(
                    "ParameterStatus name is not terminated".into(),
                ))?;
            let value_start = name_end + 1;
            let value_end = payload[value_start..].iter().position(|&b| b == 0).ok_or(
                PostgresError::Protocol("ParameterStatus value is not terminated".into()),
            )? + value_start;
            if value_end + 1 != payload.len() {
                return Err(PostgresError::Protocol(
                    "ParameterStatus contains trailing bytes".into(),
                ));
            }
            let name = std::str::from_utf8(&payload[..name_end]).map_err(|_| {
                PostgresError::Protocol("invalid ParameterStatus name UTF-8".into())
            })?;
            let value = std::str::from_utf8(&payload[value_start..value_end]).map_err(|_| {
                PostgresError::Protocol("invalid ParameterStatus value UTF-8".into())
            })?;
            let _ = (name, value);
            Ok(BackendMessage::ParameterStatus)
        }
        b'K' => {
            if payload.len() < 8 {
                return Err(PostgresError::Protocol(
                    "invalid BackendKeyData length".into(),
                ));
            }
            let process_id = i32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
            let secret_key = i32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
            let _ = (process_id, secret_key);
            Ok(BackendMessage::BackendKeyData)
        }
        b'1' => Ok(BackendMessage::ParseComplete),
        b'2' => Ok(BackendMessage::BindComplete),
        b'n' => Ok(BackendMessage::NoData),
        _ => Err(PostgresError::Protocol(
            ProtocolError::UnknownBackendMessage(tag),
        )),
    }
}

pub(crate) fn parse_error_response(payload: &[u8]) -> ServerError {
    let mut offset = 0;
    let mut error = ServerError::new();

    while offset < payload.len() {
        let field_type = payload[offset];
        if field_type == 0 {
            break;
        }
        offset += 1;

        let mut end = offset;
        while end < payload.len() && payload[end] != 0 {
            end += 1;
        }
        if end >= payload.len() {
            break;
        }
        match field_type {
            b'S' => error.severity.set(&payload[offset..end]),
            b'C' => error.code.set(&payload[offset..end]),
            b'M' => error.message.set(&payload[offset..end]),
            b'D' => error.detail.set(&payload[offset..end]),
            _ => {}
        }
        offset = end + 1;
    }

    error
}

pub(crate) fn parse_row_description_in<A: Allocator + Clone>(
    payload: &[u8],
    allocator: A,
) -> Result<Vec<Column<A>, A>, PostgresError> {
    if payload.len() < 2 {
        return Err(PostgresError::System(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid RowDescription length",
        )));
    }
    let num_columns = usize::try_from(i16::from_be_bytes([payload[0], payload[1]]))
        .map_err(|_| PostgresError::Protocol("negative RowDescription column count".into()))?;
    let mut offset = 2usize;
    let mut columns = Vec::new_in(allocator.clone());
    columns.try_reserve_exact(num_columns).map_err(|_| {
        PostgresError::System(std::io::Error::new(
            std::io::ErrorKind::OutOfMemory,
            "could not allocate RowDescription metadata",
        ))
    })?;

    for _ in 0..num_columns {
        let mut end = offset;
        while end < payload.len() && payload[end] != 0 {
            end += 1;
        }
        if end >= payload.len() {
            return Err(PostgresError::System(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid RowDescription column name",
            )));
        }
        let name = std::str::from_utf8(&payload[offset..end])
            .map_err(|_| PostgresError::Protocol("invalid column name UTF-8".into()))?;
        offset = end + 1;

        let attributes_end = offset.checked_add(18).ok_or(PostgresError::Protocol(
            "invalid RowDescription column attributes".into(),
        ))?;
        if attributes_end > payload.len() {
            return Err(PostgresError::System(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid RowDescription column attributes",
            )));
        }
        let type_oid = i32::from_be_bytes([
            payload[offset + 6],
            payload[offset + 7],
            payload[offset + 8],
            payload[offset + 9],
        ]);
        let format = i16::from_be_bytes([payload[offset + 16], payload[offset + 17]]);

        columns.push(Column {
            name: try_string_from_str_in(name, allocator.clone())?,
            type_oid,
            format,
        });

        offset = attributes_end;
    }

    Ok(columns)
}

pub(crate) fn parse_data_row_in<A: Allocator>(
    payload: &[u8],
    allocator: A,
) -> Result<Vec<Option<&[u8]>, A>, PostgresError> {
    if payload.len() < 2 {
        return Err(PostgresError::System(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid DataRow length",
        )));
    }
    let num_values = usize::try_from(i16::from_be_bytes([payload[0], payload[1]]))
        .map_err(|_| PostgresError::Protocol("negative DataRow value count".into()))?;
    let mut offset = 2usize;
    let mut values = Vec::new_in(allocator);
    values.try_reserve_exact(num_values).map_err(|_| {
        PostgresError::System(std::io::Error::new(
            std::io::ErrorKind::OutOfMemory,
            "could not allocate DataRow metadata",
        ))
    })?;

    for _ in 0..num_values {
        let header_end = offset.checked_add(4).ok_or(PostgresError::Protocol(
            "invalid DataRow value header".into(),
        ))?;
        if header_end > payload.len() {
            return Err(PostgresError::System(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid DataRow value header",
            )));
        }
        let val_len = i32::from_be_bytes([
            payload[offset],
            payload[offset + 1],
            payload[offset + 2],
            payload[offset + 3],
        ]);
        offset = header_end;

        if val_len == -1 {
            values.push(None);
        } else if val_len < -1 {
            return Err(PostgresError::Protocol(
                "invalid negative DataRow value length".into(),
            ));
        } else {
            let len = usize::try_from(val_len)
                .map_err(|_| PostgresError::Protocol("invalid DataRow value length".into()))?;
            let end = offset.checked_add(len).ok_or(PostgresError::Protocol(
                "invalid DataRow value content".into(),
            ))?;
            if end > payload.len() {
                return Err(PostgresError::System(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "invalid DataRow value content",
                )));
            }
            values.push(Some(&payload[offset..end]));
            offset = end;
        }
    }

    Ok(values)
}

fn try_string_from_str_in<A: Allocator + Clone>(
    value: &str,
    allocator: A,
) -> Result<String<A>, PostgresError> {
    let mut bytes = Vec::new_in(allocator);
    bytes.try_reserve_exact(value.len()).map_err(|_| {
        PostgresError::System(std::io::Error::new(
            std::io::ErrorKind::OutOfMemory,
            "could not allocate PostgreSQL string",
        ))
    })?;
    bytes.extend_from_slice(value.as_bytes());
    // `value` is already valid UTF-8, and the bytes are copied unchanged.
    Ok(String::from_utf8_in(bytes).expect("copied UTF-8 remains valid"))
}
