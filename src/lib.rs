use std::collections::HashMap;
use std::fmt::{self, Display};
use std::hash::Hash;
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

/// A combinator expression parameterized over rule names `N`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Combinator<N: Display + Hash> {
    /// Always succeeds without consuming input.
    Empty,
    /// Matches the end of input.
    Eof,
    /// Matches a raw-byte or Unicode terminal atom.
    Atom(Atom),
    /// References another named rule in the [`ParserSet`].
    RuleRef(N),
    /// Matches each child node in order.
    Sequence(Vec<Node<N>>),
    /// Ordered choice: matches the first succeeding child node.
    Choice(Vec<Node<N>>),
    /// Matches zero or one occurrence of the inner node.
    Optional(Box<Node<N>>),
    /// Matches zero or more occurrences of the inner node.
    ZeroOrMore(Box<Node<N>>),
    /// Matches one or more occurrences of the inner node.
    OneOrMore(Box<Node<N>>),
    /// Matches between `min` and optional `max` (inclusive) occurrences of the inner node.
    Repeat {
        node: Box<Node<N>>,
        min: usize,
        max: Option<usize>,
    },
    /// Positive lookahead: succeeds if the inner node matches, without consuming input.
    And(Box<Node<N>>),
    /// Negative lookahead: succeeds if the inner node does not match, without consuming input.
    Not(Box<Node<N>>),
}

impl<N: Display + Hash> Display for Combinator<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Combinator::Empty => write!(f, "ε"),
            Combinator::Eof => write!(f, "EOF"),
            Combinator::Atom(atom) => write!(f, "{atom}"),
            Combinator::RuleRef(name) => write!(f, "{name}"),
            Combinator::Sequence(nodes) => {
                write!(f, "(")?;
                for (i, node) in nodes.iter().enumerate() {
                    if i > 0 {
                        write!(f, " ")?;
                    }
                    write!(f, "{node}")?;
                }
                write!(f, ")")
            }
            Combinator::Choice(nodes) => {
                write!(f, "(")?;
                for (i, node) in nodes.iter().enumerate() {
                    if i > 0 {
                        write!(f, " | ")?;
                    }
                    write!(f, "{node}")?;
                }
                write!(f, ")")
            }
            Combinator::Optional(node) => write!(f, "{node}?"),
            Combinator::ZeroOrMore(node) => write!(f, "{node}*"),
            Combinator::OneOrMore(node) => write!(f, "{node}+"),
            Combinator::Repeat { node, min, max } => match max {
                Some(max) => write!(f, "{node}{{{min},{max}}}"),
                None => write!(f, "{node}{{{min},}}"),
            },
            Combinator::And(node) => write!(f, "&{node}"),
            Combinator::Not(node) => write!(f, "!{node}"),
        }
    }
}

/// A node in a parser-combinator tree.
///
/// The `exported` flag controls whether the matched content of this node is
/// included in the parser's output.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Node<N: Display + Hash> {
    /// The combinator expression represented by this node.
    pub kind: Combinator<N>,
    /// Whether the matched content of this node is included in output.
    pub exported: bool,
}

impl<N: Display + Hash> Node<N> {
    /// Creates a new node with an explicit `exported` flag.
    pub fn new(kind: Combinator<N>, exported: bool) -> Self {
        Self { kind, exported }
    }

    /// Creates a node whose matched content is included in output (`exported: true`).
    pub fn exported(kind: Combinator<N>) -> Self {
        Self {
            kind,
            exported: true,
        }
    }

    /// Creates a node whose matched content is excluded from output (`exported: false`).
    pub fn silent(kind: Combinator<N>) -> Self {
        Self {
            kind,
            exported: false,
        }
    }

    /// Sets the `exported` flag and returns the updated node.
    pub fn with_exported(mut self, exported: bool) -> Self {
        self.exported = exported;
        self
    }

    /// Creates an exported `Empty` node.
    pub fn empty() -> Self {
        Self::exported(Combinator::Empty)
    }

    /// Creates an exported `Eof` node.
    pub fn eof() -> Self {
        Self::exported(Combinator::Eof)
    }

    /// Creates an exported raw-byte terminal node.
    pub fn raw_bytes(pattern: BytePattern) -> Self {
        Self::exported(Combinator::Atom(Atom::RawBytes(pattern)))
    }

    /// Creates an exported Unicode terminal node.
    pub fn unicode(pattern: UnicodePattern) -> Self {
        Self::exported(Combinator::Atom(Atom::Unicode(pattern)))
    }

    /// Creates an exported rule-reference node.
    pub fn rule_ref(name: N) -> Self {
        Self::exported(Combinator::RuleRef(name))
    }

    /// Creates an exported sequence node.
    pub fn sequence(nodes: Vec<Node<N>>) -> Self {
        Self::exported(Combinator::Sequence(nodes))
    }

    /// Creates an exported ordered-choice node.
    pub fn choice(nodes: Vec<Node<N>>) -> Self {
        Self::exported(Combinator::Choice(nodes))
    }

    /// Creates an exported optional (`?`) node.
    pub fn optional(node: Node<N>) -> Self {
        Self::exported(Combinator::Optional(Box::new(node)))
    }

    /// Creates an exported zero-or-more (`*`) node.
    pub fn zero_or_more(node: Node<N>) -> Self {
        Self::exported(Combinator::ZeroOrMore(Box::new(node)))
    }

    /// Creates an exported one-or-more (`+`) node.
    pub fn one_or_more(node: Node<N>) -> Self {
        Self::exported(Combinator::OneOrMore(Box::new(node)))
    }

    /// Creates an exported bounded/unbounded repetition node.
    pub fn repeat(node: Node<N>, min: usize, max: Option<usize>) -> Self {
        Self::exported(Combinator::Repeat {
            node: Box::new(node),
            min,
            max,
        })
    }

    /// Creates a silent positive lookahead (`&`) node.
    pub fn and(node: Node<N>) -> Self {
        Self::silent(Combinator::And(Box::new(node)))
    }

    /// Creates a silent negative lookahead (`!`) node.
    pub fn not(node: Node<N>) -> Self {
        Self::silent(Combinator::Not(Box::new(node)))
    }
}

impl<N: Display + Hash> Display for Node<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.exported {
            write!(f, "{}", self.kind)
        } else {
            write!(f, "~{}", self.kind)
        }
    }
}

/// Validation errors returned by [`ParserSet::validate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidationError<N: Display + Hash> {
    /// The configured entry rule does not exist in the set.
    MissingEntry(N),
    /// A rule references another rule that is not defined in the set.
    UndefinedRule { from: N, target: N },
    /// A `Repeat` node has `min > max`.
    InvalidRepeatBounds { rule: N, min: usize, max: usize },
    /// A byte or Unicode range is empty (`start > end`).
    EmptyRange { rule: N },
}

impl<N: Display + Hash> Display for ValidationError<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ValidationError::MissingEntry(name) => {
                write!(f, "entry rule '{name}' is not defined")
            }
            ValidationError::UndefinedRule { from, target } => {
                write!(f, "rule '{from}' references undefined rule '{target}'")
            }
            ValidationError::InvalidRepeatBounds { rule, min, max } => {
                write!(
                    f,
                    "rule '{rule}' has invalid repeat bounds: min ({min}) > max ({max})"
                )
            }
            ValidationError::EmptyRange { rule } => {
                write!(f, "rule '{rule}' contains an empty range")
            }
        }
    }
}

impl<N: Display + Hash + fmt::Debug> std::error::Error for ValidationError<N> {}

/// A set of named parser-combinator rules.
///
/// Rule names `N` are generic and require [`Display`] and [`Hash`] (with [`Eq`]
/// required for lookup and mutation operations).
#[derive(Debug, Clone)]
pub struct ParserSet<N: Display + Hash> {
    rules: HashMap<N, Node<N>>,
    entry: Option<N>,
}

impl<N: Display + Hash + Eq> PartialEq for ParserSet<N> {
    fn eq(&self, other: &Self) -> bool {
        self.entry == other.entry && self.rules == other.rules
    }
}

impl<N: Display + Hash + Eq> Eq for ParserSet<N> {}

impl<N: Display + Hash> Default for ParserSet<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<N: Display + Hash> ParserSet<N> {
    /// Creates an empty parser-combinator set.
    pub fn new() -> Self {
        Self {
            rules: HashMap::new(),
            entry: None,
        }
    }

    /// Creates an empty parser-combinator set with a designated entry rule name.
    pub fn with_entry(entry: N) -> Self {
        Self {
            rules: HashMap::new(),
            entry: Some(entry),
        }
    }

    /// Sets the entry rule name.
    pub fn set_entry(&mut self, entry: N) {
        self.entry = Some(entry);
    }

    /// Returns the entry rule name, if configured.
    pub fn entry(&self) -> Option<&N> {
        self.entry.as_ref()
    }

    /// Returns the number of named rules in the set.
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// Returns `true` if the set contains no rules.
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Iterates over all `(name, node)` pairs in the set.
    pub fn rules(&self) -> impl Iterator<Item = (&N, &Node<N>)> {
        self.rules.iter()
    }
}

impl<N: Display + Hash + Eq> ParserSet<N> {
    /// Inserts or replaces a named rule, returning the previous node if one existed.
    pub fn add_rule(&mut self, name: N, node: Node<N>) -> Option<Node<N>> {
        self.rules.insert(name, node)
    }

    /// Returns a reference to the node for `name`, if present.
    pub fn get_rule(&self, name: &N) -> Option<&Node<N>> {
        self.rules.get(name)
    }

    /// Returns a mutable reference to the node for `name`, if present.
    pub fn get_rule_mut(&mut self, name: &N) -> Option<&mut Node<N>> {
        self.rules.get_mut(name)
    }

    /// Removes and returns the node for `name`, if present.
    pub fn remove_rule(&mut self, name: &N) -> Option<Node<N>> {
        self.rules.remove(name)
    }

    /// Returns `true` if a rule with `name` exists in the set.
    pub fn contains_rule(&self, name: &N) -> bool {
        self.rules.contains_key(name)
    }
}

impl<N: Display + Hash + Eq + Clone> ParserSet<N> {
    /// Validates that the entry rule and all rule references exist, and that
    /// repetition bounds and ranges are well-formed.
    pub fn validate(&self) -> Result<(), Vec<ValidationError<N>>> {
        let mut errors = Vec::new();

        if let Some(entry) = &self.entry
            && !self.rules.contains_key(entry)
        {
            errors.push(ValidationError::MissingEntry(entry.clone()));
        }

        for (rule_name, node) in &self.rules {
            self.validate_node(rule_name, node, &mut errors);
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    fn validate_node(&self, rule_name: &N, node: &Node<N>, errors: &mut Vec<ValidationError<N>>) {
        match &node.kind {
            Combinator::Empty | Combinator::Eof => {}
            Combinator::Atom(Atom::RawBytes(BytePattern::Range(r))) if r.is_empty() => {
                errors.push(ValidationError::EmptyRange {
                    rule: rule_name.clone(),
                });
            }
            Combinator::Atom(Atom::Unicode(UnicodePattern::Range(r))) if r.is_empty() => {
                errors.push(ValidationError::EmptyRange {
                    rule: rule_name.clone(),
                });
            }
            Combinator::Atom(_) => {}
            Combinator::RuleRef(target) => {
                if !self.rules.contains_key(target) {
                    errors.push(ValidationError::UndefinedRule {
                        from: rule_name.clone(),
                        target: target.clone(),
                    });
                }
            }
            Combinator::Sequence(children) | Combinator::Choice(children) => {
                for child in children {
                    self.validate_node(rule_name, child, errors);
                }
            }
            Combinator::Optional(inner)
            | Combinator::ZeroOrMore(inner)
            | Combinator::OneOrMore(inner)
            | Combinator::And(inner)
            | Combinator::Not(inner) => {
                self.validate_node(rule_name, inner, errors);
            }
            Combinator::Repeat {
                node: inner,
                min,
                max,
            } => {
                if let Some(max) = max
                    && min > max
                {
                    errors.push(ValidationError::InvalidRepeatBounds {
                        rule: rule_name.clone(),
                        min: *min,
                        max: *max,
                    });
                }
                self.validate_node(rule_name, inner, errors);
            }
        }
    }
}

impl<N: Display + Hash> Display for ParserSet<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(entry) = &self.entry {
            writeln!(f, "entry: {entry}")?;
        }
        for (name, node) in &self.rules {
            writeln!(f, "{name} := {node}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    enum CustomRule {
        Packet,
        Magic,
        Payload,
        Tag,
    }

    impl Display for CustomRule {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                CustomRule::Packet => write!(f, "packet"),
                CustomRule::Magic => write!(f, "magic"),
                CustomRule::Payload => write!(f, "payload"),
                CustomRule::Tag => write!(f, "tag"),
            }
        }
    }

    #[test]
    fn builds_and_validates_mixed_bytes_and_unicode_parser_set() {
        let mut set = ParserSet::with_entry(CustomRule::Packet);

        // Silent raw-byte magic header (not exported in output)
        set.add_rule(
            CustomRule::Magic,
            Node::raw_bytes(BytePattern::Bytes(vec![0x89, 0x50, 0x4E, 0x47])).with_exported(false),
        );

        // Exported Unicode tag
        set.add_rule(
            CustomRule::Tag,
            Node::one_or_more(Node::unicode(UnicodePattern::Range('a'..='z'))),
        );

        // Exported raw-byte payload
        set.add_rule(
            CustomRule::Payload,
            Node::repeat(Node::raw_bytes(BytePattern::Any), 1, Some(64)),
        );

        // Top-level packet combining raw bytes and Unicode rules
        set.add_rule(
            CustomRule::Packet,
            Node::sequence(vec![
                Node::rule_ref(CustomRule::Magic).with_exported(false),
                Node::unicode(UnicodePattern::Char(':')).with_exported(false),
                Node::rule_ref(CustomRule::Tag),
                Node::rule_ref(CustomRule::Payload),
                Node::eof().with_exported(false),
            ]),
        );

        assert_eq!(set.len(), 4);
        assert_eq!(set.entry(), Some(&CustomRule::Packet));
        assert!(!set.get_rule(&CustomRule::Magic).unwrap().exported);
        assert!(set.get_rule(&CustomRule::Tag).unwrap().exported);
        assert!(set.validate().is_ok());
    }

    #[test]
    fn works_with_string_rule_names_and_detects_validation_errors() {
        let mut set: ParserSet<&str> = ParserSet::with_entry("missing_entry");
        set.add_rule(
            "bad_rule",
            Node::sequence(vec![
                Node::rule_ref("undefined"),
                Node::repeat(Node::raw_bytes(BytePattern::Byte(0xFF)), 5, Some(2)),
                Node::unicode(UnicodePattern::Range('z'..='a')),
            ]),
        );

        let errors = set.validate().unwrap_err();
        assert_eq!(errors.len(), 4);
        assert!(errors.contains(&ValidationError::MissingEntry("missing_entry")));
        assert!(errors.contains(&ValidationError::UndefinedRule {
            from: "bad_rule",
            target: "undefined",
        }));
        assert!(errors.contains(&ValidationError::InvalidRepeatBounds {
            rule: "bad_rule",
            min: 5,
            max: 2,
        }));
        assert!(errors.contains(&ValidationError::EmptyRange { rule: "bad_rule" }));
    }

    #[test]
    fn display_shows_exported_and_silent_nodes() {
        let exported = Node::<&str>::unicode(UnicodePattern::Str("hello".into()));
        let silent = Node::<&str>::raw_bytes(BytePattern::Byte(0x0A)).with_exported(false);

        assert_eq!(exported.to_string(), "\"hello\"");
        assert_eq!(silent.to_string(), "~0x0A");
    }
}
