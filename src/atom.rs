use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{self, Display};
use core::ops::RangeInclusive;

/// A single inclusion or exclusion matcher within a [`ByteClass`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ByteRange {
    /// Matches a single exact byte.
    Byte(u8),
    /// Matches any byte within the inclusive range.
    Range(RangeInclusive<u8>),
}

impl ByteRange {
    /// Returns `true` if `byte` matches this item.
    pub fn matches(&self, byte: u8) -> bool {
        match self {
            ByteRange::Byte(b) => *b == byte,
            ByteRange::Range(range) => range.contains(&byte),
        }
    }

    /// Returns `true` if this item is an empty range (`start > end`).
    pub fn is_empty(&self) -> bool {
        match self {
            ByteRange::Byte(_) => false,
            ByteRange::Range(range) => range.is_empty(),
        }
    }
}

impl Display for ByteRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ByteRange::Byte(b) => write!(f, "0x{b:02X}"),
            ByteRange::Range(range) => {
                write!(f, "0x{:02X}..=0x{:02X}", range.start(), range.end())
            }
        }
    }
}

/// A composite raw-byte class with optional inclusions and exclusions.
///
/// Semantics:
/// - If `include` is empty, any byte matches unless excluded by `exclude`.
/// - If `include` is non-empty, a byte must match at least one item in `include`
///   and must not match any item in `exclude`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct ByteClass {
    /// Included bytes/ranges. When empty, all bytes are implicitly included.
    pub include: Vec<ByteRange>,
    /// Excluded bytes/ranges.
    pub exclude: Vec<ByteRange>,
}

impl ByteClass {
    /// Creates an empty byte class (matches any byte until inclusions/exclusions are added).
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a single included byte.
    pub fn byte(mut self, b: u8) -> Self {
        self.include.push(ByteRange::Byte(b));
        self
    }

    /// Adds an inclusive included byte range.
    pub fn range(mut self, range: RangeInclusive<u8>) -> Self {
        self.include.push(ByteRange::Range(range));
        self
    }

    /// Adds a single excluded byte.
    pub fn not_byte(mut self, b: u8) -> Self {
        self.exclude.push(ByteRange::Byte(b));
        self
    }

    /// Adds an inclusive excluded byte range.
    pub fn not_range(mut self, range: RangeInclusive<u8>) -> Self {
        self.exclude.push(ByteRange::Range(range));
        self
    }

    /// Returns `true` if `byte` matches this class.
    pub fn matches(&self, byte: u8) -> bool {
        let included = self.include.is_empty() || self.include.iter().any(|r| r.matches(byte));
        included && !self.exclude.iter().any(|r| r.matches(byte))
    }

    /// Returns `true` if any included or excluded range is empty (`start > end`).
    pub fn has_empty_range(&self) -> bool {
        self.include.iter().any(ByteRange::is_empty) || self.exclude.iter().any(ByteRange::is_empty)
    }

    /// Precomputes a 256-entry lookup table (`1` if matching, `0` otherwise).
    pub fn to_table(&self) -> [u8; 256] {
        let mut table = [0u8; 256];
        for b in 0u8..=255 {
            if self.matches(b) {
                table[b as usize] = 1;
            }
        }
        table
    }
}

impl Display for ByteClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "b[")?;
        let mut first = true;
        for item in &self.include {
            if !first {
                write!(f, ", ")?;
            }
            write!(f, "{item}")?;
            first = false;
        }
        for item in &self.exclude {
            if !first {
                write!(f, ", ")?;
            }
            write!(f, "!{item}")?;
            first = false;
        }
        write!(f, "]")
    }
}

/// A single inclusion or exclusion matcher within a [`UnicodeClass`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum UnicodeRange {
    /// Matches a single exact Unicode scalar value.
    Char(char),
    /// Matches any Unicode scalar value within the inclusive range.
    Range(RangeInclusive<char>),
}

impl UnicodeRange {
    /// Returns `true` if `ch` matches this item.
    pub fn matches(&self, ch: char) -> bool {
        match self {
            UnicodeRange::Char(c) => *c == ch,
            UnicodeRange::Range(range) => range.contains(&ch),
        }
    }

    /// Returns `true` if this item is an empty range (`start > end`).
    pub fn is_empty(&self) -> bool {
        match self {
            UnicodeRange::Char(_) => false,
            UnicodeRange::Range(range) => range.is_empty(),
        }
    }

    /// Returns `true` if every character matched by this item is single-byte ASCII (`<= 0x7F`).
    pub fn is_ascii_only(&self) -> bool {
        match self {
            UnicodeRange::Char(c) => c.is_ascii(),
            UnicodeRange::Range(range) => (*range.end() as u32) <= 0x7F,
        }
    }
}

impl Display for UnicodeRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UnicodeRange::Char(c) => write!(f, "{c:?}"),
            UnicodeRange::Range(range) => write!(f, "{:?}..={:?}", range.start(), range.end()),
        }
    }
}

/// A composite Unicode scalar-value class with optional inclusions and exclusions.
///
/// Semantics:
/// - If `include` is empty, any Unicode scalar value matches unless excluded by `exclude`.
/// - If `include` is non-empty, a `char` must match at least one item in `include`
///   and must not match any item in `exclude`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct UnicodeClass {
    /// Included chars/ranges. When empty, all Unicode scalar values are implicitly included.
    pub include: Vec<UnicodeRange>,
    /// Excluded chars/ranges.
    pub exclude: Vec<UnicodeRange>,
}

impl UnicodeClass {
    /// Creates an empty Unicode class (matches any `char` until inclusions/exclusions are added).
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a single included `char`.
    pub fn char(mut self, c: char) -> Self {
        self.include.push(UnicodeRange::Char(c));
        self
    }

    /// Adds an inclusive included `char` range.
    pub fn range(mut self, range: RangeInclusive<char>) -> Self {
        self.include.push(UnicodeRange::Range(range));
        self
    }

    /// Adds a single excluded `char`.
    pub fn not_char(mut self, c: char) -> Self {
        self.exclude.push(UnicodeRange::Char(c));
        self
    }

    /// Adds an inclusive excluded `char` range.
    pub fn not_range(mut self, range: RangeInclusive<char>) -> Self {
        self.exclude.push(UnicodeRange::Range(range));
        self
    }

    /// Returns `true` if `ch` matches this class.
    pub fn matches(&self, ch: char) -> bool {
        let included = self.include.is_empty() || self.include.iter().any(|r| r.matches(ch));
        included && !self.exclude.iter().any(|r| r.matches(ch))
    }

    /// Returns `true` if any included or excluded range is empty (`start > end`).
    pub fn has_empty_range(&self) -> bool {
        self.include.iter().any(UnicodeRange::is_empty)
            || self.exclude.iter().any(UnicodeRange::is_empty)
    }

    /// Returns `true` if every character matched by this class is guaranteed to be
    /// single-byte ASCII (`<= 0x7F`).
    pub fn is_ascii_only(&self) -> bool {
        !self.include.is_empty() && self.include.iter().all(UnicodeRange::is_ascii_only)
    }
}

impl Display for UnicodeClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[")?;
        let mut first = true;
        for item in &self.include {
            if !first {
                write!(f, ", ")?;
            }
            write!(f, "{item}")?;
            first = false;
        }
        for item in &self.exclude {
            if !first {
                write!(f, ", ")?;
            }
            write!(f, "!{item}")?;
            first = false;
        }
        write!(f, "]")
    }
}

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
    /// Matches any single byte belonging to a composite [`ByteClass`].
    Class(ByteClass),
    /// Matches an exact number of arbitrary raw bytes as a single token.
    Take(usize),
    /// Matches a contiguous run of raw bytes belonging to `class`, emitting a single token.
    Run {
        class: ByteClass,
        min: usize,
        max: Option<usize>,
    },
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
            BytePattern::Class(class) => write!(f, "{class}"),
            BytePattern::Take(n) => write!(f, "b.{{{n}}}"),
            BytePattern::Run { class, min, max } => match max {
                Some(max) => write!(f, "{class}{{{min},{max}}}"),
                None => write!(f, "{class}{{{min},}}"),
            },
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
    /// Matches any single Unicode scalar value belonging to a composite [`UnicodeClass`].
    Class(UnicodeClass),
    /// Matches a contiguous run of UTF-8 scalar values belonging to `class`, emitting a single token.
    Run {
        class: UnicodeClass,
        min: usize,
        max: Option<usize>,
    },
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
            UnicodePattern::Class(class) => write!(f, "{class}"),
            UnicodePattern::Run { class, min, max } => match max {
                Some(max) => write!(f, "{class}{{{min},{max}}}"),
                None => write!(f, "{class}{{{min},}}"),
            },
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
