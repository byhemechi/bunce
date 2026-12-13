use std::fmt::{self, Display};
use std::ops::RangeInclusive;

/// A terminal pattern operating on raw bytes (`u8`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum BytePattern {
    /// Matches any single byte.
    Any,
    /// Matches a single exact byte.
    Byte(u8),
    /// Matches an exact sequence of bytes.
    Bytes(Vec<u8>),
    /// Matches any single byte within the inclusive range.
    Range(RangeInclusive<u8>),
    /// Matches any single byte present in the set.
    OneOf(Vec<u8>),
}

impl Display for BytePattern {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BytePattern::Any => write!(f, "b."),
            BytePattern::Byte(b) => write!(f, "0x{b:02X}"),
            BytePattern::Bytes(bytes) => {
                write!(f, "b[")?;
                for (i, b) in bytes.iter().enumerate() {
                    if i > 0 {
                        write!(f, " ")?;
                    }
                    write!(f, "{b:02X}")?;
                }
                write!(f, "]")
            }
            BytePattern::Range(range) => {
                write!(f, "0x{:02X}..=0x{:02X}", range.start(), range.end())
            }
            BytePattern::OneOf(bytes) => {
                write!(f, "b{{")?;
                for (i, b) in bytes.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "0x{b:02X}")?;
                }
                write!(f, "}}")
            }
        }
    }
}

/// A terminal pattern operating on Unicode scalar values (`char` / UTF-8 `&str`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum UnicodePattern {
    /// Matches any single Unicode scalar value.
    Any,
    /// Matches a single exact Unicode scalar value.
    Char(char),
    /// Matches an exact UTF-8 string.
    Str(String),
    /// Matches any single `char` within the inclusive range.
    Range(RangeInclusive<char>),
    /// Matches any single `char` present in the set.
    OneOf(Vec<char>),
}

impl Display for UnicodePattern {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UnicodePattern::Any => write!(f, "."),
            UnicodePattern::Char(c) => write!(f, "{c:?}"),
            UnicodePattern::Str(s) => write!(f, "{s:?}"),
            UnicodePattern::Range(range) => write!(f, "{:?}..={:?}", range.start(), range.end()),
            UnicodePattern::OneOf(chars) => {
                write!(f, "[")?;
                for c in chars {
                    write!(f, "{}", c.escape_default())?;
                }
                write!(f, "]")
            }
        }
    }
}

/// A terminal atom in a parser combinator, supporting either raw bytes or Unicode.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Atom {
    /// Match against raw byte input.
    RawBytes(BytePattern),
    /// Match against Unicode text input.
    Unicode(UnicodePattern),
}

impl Display for Atom {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Atom::RawBytes(pat) => write!(f, "{pat}"),
            Atom::Unicode(pat) => write!(f, "{pat}"),
        }
    }
}
