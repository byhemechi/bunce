use alloc::vec::Vec;
use core::fmt::{self, Display};

use crate::atom::{Atom, BytePattern, UnicodePattern};
use crate::combinator::{Combinator, Node};
use crate::compiler::Compiler;

/// Validation errors returned by [`ParserSet::validate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidationError<N> {
    /// The configured entry rule does not exist in the set.
    MissingEntry(N),
    /// A rule references another rule that is not defined in the set.
    UndefinedRule { from: N, target: N },
    /// A `Repeat` node has `min > max`.
    InvalidRepeatBounds { rule: N, min: usize, max: usize },
    /// A byte or Unicode range is empty (`start > end`).
    EmptyRange { rule: N },
}

impl<N: Display> Display for ValidationError<N> {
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

impl<N: Display + fmt::Debug> core::error::Error for ValidationError<N> {}

/// A set of named parser-combinator rules.
///
/// Rule names `N` are generic; lookup, mutation, and validation require
/// [`PartialEq`] (plus [`Clone`] for validation).
#[derive(Debug, Clone)]
pub struct ParserSet<N> {
    rules: Vec<(N, Node<N>)>,
    entry: Option<N>,
}

impl<N: PartialEq> PartialEq for ParserSet<N> {
    fn eq(&self, other: &Self) -> bool {
        self.entry == other.entry
            && self.rules.len() == other.rules.len()
            && self
                .rules
                .iter()
                .all(|(name, node)| other.get_rule(name) == Some(node))
    }
}

impl<N: Eq> Eq for ParserSet<N> {}

impl<N> Default for ParserSet<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<N> ParserSet<N> {
    /// Creates an empty parser-combinator set.
    pub fn new() -> Self {
        Self {
            rules: Vec::new(),
            entry: None,
        }
    }

    /// Creates an empty parser-combinator set with a designated entry rule name.
    pub fn with_entry(entry: N) -> Self {
        Self {
            rules: Vec::new(),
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
        self.rules.iter().map(|(name, node)| (name, node))
    }

    /// Consumes this parser set and compiles it using the given [`Compiler`].
    pub fn compile_with<C: Compiler<N>>(self, compiler: &C) -> Result<C::Program, C::Error> {
        compiler.compile(self)
    }
}

impl<N: PartialEq> ParserSet<N> {
    /// Inserts or replaces a named rule, returning the previous node if one existed.
    pub fn add_rule(&mut self, name: N, node: Node<N>) -> Option<Node<N>> {
        if let Some((_, existing)) = self.rules.iter_mut().find(|(k, _)| k == &name) {
            Some(core::mem::replace(existing, node))
        } else {
            self.rules.push((name, node));
            None
        }
    }

    /// Returns a reference to the node for `name`, if present.
    pub fn get_rule(&self, name: &N) -> Option<&Node<N>> {
        self.rules.iter().find(|(k, _)| k == name).map(|(_, v)| v)
    }

    /// Returns a mutable reference to the node for `name`, if present.
    pub fn get_rule_mut(&mut self, name: &N) -> Option<&mut Node<N>> {
        self.rules
            .iter_mut()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v)
    }

    /// Removes and returns the node for `name`, if present.
    pub fn remove_rule(&mut self, name: &N) -> Option<Node<N>> {
        let idx = self.rules.iter().position(|(k, _)| k == name)?;
        Some(self.rules.remove(idx).1)
    }

    /// Returns `true` if a rule with `name` exists in the set.
    pub fn contains_rule(&self, name: &N) -> bool {
        self.rules.iter().any(|(k, _)| k == name)
    }
}

impl<N: PartialEq + Clone> ParserSet<N> {
    /// Validates that the entry rule and all rule references exist, and that
    /// repetition bounds and ranges are well-formed.
    pub fn validate(&self) -> Result<(), Vec<ValidationError<N>>> {
        let mut errors = Vec::new();

        if let Some(entry) = &self.entry
            && !self.contains_rule(entry)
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
            Combinator::Atom(Atom::RawBytes(BytePattern::Class(class))) => {
                if class.has_empty_range() {
                    errors.push(ValidationError::EmptyRange {
                        rule: rule_name.clone(),
                    });
                }
            }
            Combinator::Atom(Atom::RawBytes(BytePattern::Run { class, min, max })) => {
                if class.has_empty_range() {
                    errors.push(ValidationError::EmptyRange {
                        rule: rule_name.clone(),
                    });
                }
                if let Some(max) = max
                    && min > max
                {
                    errors.push(ValidationError::InvalidRepeatBounds {
                        rule: rule_name.clone(),
                        min: *min,
                        max: *max,
                    });
                }
            }
            Combinator::Atom(Atom::Unicode(UnicodePattern::Range(r))) if r.is_empty() => {
                errors.push(ValidationError::EmptyRange {
                    rule: rule_name.clone(),
                });
            }
            Combinator::Atom(Atom::Unicode(UnicodePattern::Class(class))) => {
                if class.has_empty_range() {
                    errors.push(ValidationError::EmptyRange {
                        rule: rule_name.clone(),
                    });
                }
            }
            Combinator::Atom(Atom::Unicode(UnicodePattern::Run { class, min, max })) => {
                if class.has_empty_range() {
                    errors.push(ValidationError::EmptyRange {
                        rule: rule_name.clone(),
                    });
                }
                if let Some(max) = max
                    && min > max
                {
                    errors.push(ValidationError::InvalidRepeatBounds {
                        rule: rule_name.clone(),
                        min: *min,
                        max: *max,
                    });
                }
            }
            Combinator::Atom(_) => {}
            Combinator::RuleRef(target) => {
                if !self.contains_rule(target) {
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
            | Combinator::Not(inner)
            | Combinator::Eventually(inner)
            | Combinator::Recognize(inner)
            | Combinator::Label { node: inner, .. } => {
                self.validate_node(rule_name, inner, errors);
            }
            Combinator::RepeatUntil { node, until } => {
                self.validate_node(rule_name, node, errors);
                self.validate_node(rule_name, until, errors);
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

impl<N: Display> Display for ParserSet<N> {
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
    use alloc::vec;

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
}
