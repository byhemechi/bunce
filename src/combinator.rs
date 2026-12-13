use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{self, Display};

use crate::atom::{Atom, ByteClass, BytePattern, UnicodeClass, UnicodePattern};

/// A combinator expression parameterized over rule names `N`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Combinator<N> {
    /// Always succeeds without consuming input.
    Empty,
    /// Matches the end of input.
    Eof,
    /// Matches a raw-byte or Unicode terminal atom.
    Atom(Atom),
    /// References another named rule in the [`ParserSet`](crate::ParserSet).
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
    /// Scans forward byte-by-byte, discarding unmatched input until the target node matches.
    Eventually(Box<Node<N>>),
    /// Repeats `node` zero or more times until `until` matches (without consuming `until`).
    RepeatUntil {
        node: Box<Node<N>>,
        until: Box<Node<N>>,
    },
    /// Runs the inner node while suppressing inner events, emitting a single token for the matched span.
    Recognize(Box<Node<N>>),
    /// Attaches a human-readable expected label reported if the inner node fails.
    Label {
        node: Box<Node<N>>,
        label: String,
    },
}

impl<N: Display> Display for Combinator<N> {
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
            Combinator::Eventually(node) => write!(f, "eventually({node})"),
            Combinator::RepeatUntil { node, until } => {
                write!(f, "repeat_until({node}, {until})")
            }
            Combinator::Recognize(node) => write!(f, "@{node}"),
            Combinator::Label { node, label } => write!(f, "({node} : {label:?})"),
        }
    }
}

/// A node in a parser-combinator tree.
///
/// The `exported` flag controls whether the matched content of this node is
/// included in the parser's output.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Node<N> {
    /// The combinator expression represented by this node.
    pub kind: Combinator<N>,
    /// Whether the matched content of this node is included in output.
    pub exported: bool,
}

impl<N> Node<N> {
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

    /// Creates an exported single-byte [`ByteClass`] node.
    pub fn byte_class(class: ByteClass) -> Self {
        Self::raw_bytes(BytePattern::Class(class))
    }

    /// Creates an exported fixed-length raw-byte slice node matching `count` arbitrary bytes.
    pub fn take_bytes(count: usize) -> Self {
        Self::raw_bytes(BytePattern::Take(count))
    }

    /// Creates an exported raw-byte run node matching between `min` and optional `max` bytes
    /// belonging to `class` as a single token.
    pub fn byte_run(class: ByteClass, min: usize, max: Option<usize>) -> Self {
        Self::raw_bytes(BytePattern::Run { class, min, max })
    }

    /// Creates an exported Unicode terminal node.
    pub fn unicode(pattern: UnicodePattern) -> Self {
        Self::exported(Combinator::Atom(Atom::Unicode(pattern)))
    }

    /// Creates an exported single-character [`UnicodeClass`] node.
    pub fn utf8_class(class: UnicodeClass) -> Self {
        Self::unicode(UnicodePattern::Class(class))
    }

    /// Creates an exported UTF-8 string run node matching between `min` and optional `max`
    /// Unicode scalar values belonging to `class` as a single token.
    pub fn utf8_string(class: UnicodeClass, min: usize, max: Option<usize>) -> Self {
        Self::unicode(UnicodePattern::Run { class, min, max })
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

    /// Creates an exported `Eventually` node that skips unmatched bytes until `target` matches.
    pub fn eventually(target: Node<N>) -> Self {
        Self::exported(Combinator::Eventually(Box::new(target)))
    }

    /// Creates an exported `RepeatUntil` node that repeats `node` until `until` matches.
    pub fn repeat_until(node: Node<N>, until: Node<N>) -> Self {
        Self::exported(Combinator::RepeatUntil {
            node: Box::new(node),
            until: Box::new(until),
        })
    }

    /// Creates an exported `Recognize` node that emits a single token for the matched span.
    pub fn recognize(node: Node<N>) -> Self {
        Self::exported(Combinator::Recognize(Box::new(node)))
    }

    /// Creates an exported `Label` node attaching an expected error description.
    pub fn label(node: Node<N>, label: impl Into<String>) -> Self {
        Self::exported(Combinator::Label {
            node: Box::new(node),
            label: label.into(),
        })
    }
}

impl<N: Display> Display for Node<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.exported {
            write!(f, "{}", self.kind)
        } else {
            write!(f, "~{}", self.kind)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;

    #[test]
    fn display_shows_exported_and_silent_nodes() {
        let exported = Node::<&str>::unicode(UnicodePattern::Str("hello".into()));
        let silent = Node::<&str>::raw_bytes(BytePattern::Byte(0x0A)).with_exported(false);

        assert_eq!(exported.to_string(), "\"hello\"");
        assert_eq!(silent.to_string(), "~0x0A");
    }
}
